from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.random_agent import RandomAgent
from experiments.match_runner import run_match
from games.four_in_a_row.game import FourInARowGame
from games.odin.game import OdinGame
from games.registry import make_game
from games.schotten_totten.game import SchottenTottenGame
from interface.server import app as interface_app
from strategy.adapters.registry import get_strategy_adapter, strategy_game_keys
from strategy.analysis import analyze_store
from strategy.observer import DecisionObserver
from strategy.presets import GLOBAL_PRESETS, atlas_preset, strategy_preset
from strategy.replay import replay_match
from strategy.runner import StrategyRunner, _source_fingerprint
from strategy.service import StrategyCatalog
from strategy.sharding import merge_strategy_shards, plan_parallel_shards
from strategy.statistics import (
    paired_cluster_bootstrap,
    stratified_cluster_correlation,
    wilson_interval,
)
from strategy.store import StrategyStore
from strategy.types import StrategyExperimentSpec


def _new_store(path: Path, spec: StrategyExperimentSpec) -> StrategyStore:
    store = StrategyStore(path, create=True)
    store.begin_run("test-run", spec, {"git_revision": "test"})
    return store


def test_catalog_hides_stale_forced_move_search_without_rewriting_artifact(monkeypatch):
    from strategy.types import artifact_versions

    stale = {"principal_variation": [["PLACE", 0, 1, 0]], "action_scores": []}
    stored = {
        "player_id": 0,
        "legal_count": 1,
        "position_key": "forced",
        "action_json": '["SELECT",3]',
        "legal_actions_json": '[["SELECT",3]]',
        "post_state_features_json": "{}",
        "search_json": json.dumps(stale),
    }

    class Store:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def run_payload(self):
            return {
                "spec": {"game_key": "kingdomino"},
                "provenance": {"artifact_versions": artifact_versions("kingdomino")},
            }

        def rows(self, query, params):
            if query.startswith("SELECT * FROM matches"):
                return [{"model_by_seat_json": '{"0":"heuristic"}', "profile": "tournament"}]
            if query.startswith("SELECT * FROM decisions"):
                return [dict(stored)]
            return []

    monkeypatch.setattr("strategy.service.StrategyStore", lambda path: Store())
    catalog = StrategyCatalog()
    monkeypatch.setattr(catalog, "_path", lambda run_id: Path("fixture.sqlite"))
    decision = catalog.get_match("run", "match")["decisions"][0]
    assert "principal_variation" not in decision["search"]
    assert "stale" in decision["search"]["unavailable_reason"]
    assert json.loads(stored["search_json"]) == stale


def test_strategy_games_exclude_solitaire_and_cover_atlas_games():
    assert strategy_game_keys() == (
        "four_in_a_row",
        "schotten_totten",
        "kingdomino",
        "odin",
        "checkers",
    )


def test_four_in_a_row_preset_forbids_standard_mcts():
    assert "mcts" not in GLOBAL_PRESETS["four_in_a_row"].model_keys
    assert "mcts_trunc_8_fast" in GLOBAL_PRESETS["four_in_a_row"].model_keys
    with pytest.raises(ValueError, match="forbids standard MCTS"):
        StrategyExperimentSpec("four_in_a_row", (2,), ("mcts",))
    with pytest.raises(ValueError, match="forbids standard MCTS"):
        StrategyExperimentSpec("FOUR_IN_A_ROW", (2,), ("MCTS",))
    atlas = atlas_preset("four_in_a_row")
    assert atlas.model_keys == ("mcts_trunc_8_fast",)
    assert atlas.comparison_profiles == ()
    assert atlas.games_per_configuration == 50
    assert atlas.metadata["target_paired_blocks"] == 25
    assert atlas.metadata["intervention_blocks"] == 25
    assert atlas.metadata["max_intervention_arms"] == 12
    plan = StrategyRunner(atlas).execution_plan()
    assert plan["standard_mcts_forbidden"] is True
    assert plan["requires_streaming_or_sharding"] is False
    assert plan["estimated_total_matches"] <= 500
    assert plan["player_counts"][0]["minimum_treatment_blocks_by_model"]["mcts_trunc_8_fast"] >= 25


def test_heuristic_pilot_atlas_stays_within_a_few_thousand_matches():
    plans = [StrategyRunner(atlas_preset(game_key)).execution_plan() for game_key in GLOBAL_PRESETS]
    assert plans[0]["models"] == ["mcts_trunc_8_fast"]
    assert all(plan["models"] == ["heuristic"] for plan in plans[1:])
    assert sum(plan["estimated_total_matches"] for plan in plans) <= 5_000


def test_parallel_shards_preserve_exact_budget_and_unique_seed_ranges():
    spec = StrategyExperimentSpec("kingdomino", (2, 3, 4), ("heuristic",))
    shards = plan_parallel_shards(
        spec,
        total_games=1_000,
        run_id="kingdomino-1000",
        shards_per_player_count=4,
        intervention_arms=4,
    )
    assert len(shards) == 12
    assert sum(shard.expected_matches for shard in shards) == 1_000
    assert {shard.intervention_arms for shard in shards} == {3, 4}
    for player_count in spec.player_counts:
        seeds = [shard.spec.seed for shard in shards if shard.spec.player_counts == (player_count,)]
        assert len(seeds) == len(set(seeds))


def test_intervention_arm_limit_never_leaves_singleton_comparison_group():
    spec = StrategyExperimentSpec(
        "kingdomino",
        (3,),
        ("heuristic",),
        metadata={"max_intervention_arms": 4},
    )
    arms = StrategyRunner(spec)._opening_arms(3, 42)
    group_counts = {}
    for _treatment, group, _actions in arms:
        group_counts[group] = group_counts.get(group, 0) + 1
    assert len(arms) == 3
    assert all(count >= 2 for count in group_counts.values())


def test_completed_strategy_shards_merge_into_one_replayable_run(tmp_path: Path):
    source_root = tmp_path / "sources"
    shard_paths = []
    for index, seed in enumerate((101, 202), start=1):
        shard_spec = StrategyExperimentSpec(
            "four_in_a_row",
            (2,),
            ("random",),
            games_per_configuration=1,
            seed=seed,
            interventions=False,
        )
        runner = StrategyRunner(
            shard_spec,
            output_dir=source_root,
            run_id=f"shard-{index}",
        )
        runner.run()
        shard_paths.append(runner.store_path)

    merged_spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=2,
        interventions=False,
        metadata={"sampling_plan": "parallel_merged_campaign"},
    )
    destination = tmp_path / "merged"
    payload = merge_strategy_shards(
        merged_spec,
        shard_paths,
        destination=destination,
        run_id="merged-run",
    )

    assert payload["summary"]["matches"] == 2
    assert payload["run"]["status"] == "complete"
    verification = StrategyCatalog(tmp_path).verify_run("merged")
    assert verification["verified"] is True
    assert verification["replayed_matches"] == 2


def test_strategy_spec_rejects_ambiguous_or_empty_campaign_dimensions():
    with pytest.raises(ValueError, match="player_counts must be unique"):
        StrategyExperimentSpec("checkers", (2, 2), ("random",))
    with pytest.raises(ValueError, match="model_keys must be unique"):
        StrategyExperimentSpec("checkers", (2,), ("RANDOM", "random"))
    with pytest.raises(ValueError, match="budget profiles must be unique"):
        StrategyExperimentSpec(
            "checkers",
            (2,),
            ("random",),
            profile="TOURNAMENT",
            comparison_profiles=("tournament",),
        )
    with pytest.raises(ValueError, match="games_per_configuration"):
        strategy_preset("checkers", games=0)


def test_four_in_a_row_interventions_include_paired_responses(tmp_path: Path):
    spec = StrategyExperimentSpec("four_in_a_row", (2,), ("random",))
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="responses")
    arms = runner._opening_arms(2, 42)
    response_arms = [arm for arm in arms if arm[0].startswith("response:")]
    assert response_arms
    assert all(len(actions) == 2 for _treatment, _group, actions in response_arms)
    assert len({group for _treatment, group, _actions in response_arms}) == 4


def test_observer_does_not_change_match_outcome_or_moves(tmp_path: Path):
    spec = StrategyExperimentSpec("four_in_a_row", (2,), ("random",), games_per_configuration=1)
    game_a = FourInARowGame(seed=5)
    baseline = run_match(
        game_a,
        [RandomAgent(seed=10), RandomAgent(seed=11)],
        chance_seed=5,
    )

    with _new_store(tmp_path / "run.sqlite", spec) as store:
        store.add_match(
            match_id="match",
            run_id="test-run",
            game_key="four_in_a_row",
            player_count=2,
            seed=5,
            block_key="block",
            model_by_seat={0: "random", 1: "random"},
            holdout=False,
        )
        observer = DecisionObserver(
            match_id="match",
            store=store,
            adapter=get_strategy_adapter("four_in_a_row"),
            model_by_seat={0: "random", 1: "random"},
        )
        observed = run_match(
            FourInARowGame(seed=5),
            [RandomAgent(seed=10), RandomAgent(seed=11)],
            chance_seed=5,
            observer=observer,
        )
        decisions = store.rows("SELECT * FROM decisions")

    assert observed.rewards == baseline.rewards
    assert [move.action for move in observed.moves] == [move.action for move in baseline.moves]
    assert len(decisions) == len(observed.moves)
    assert all(json.loads(row["legal_actions_json"]) for row in decisions)
    assert all(json.loads(row["post_state_features_json"]) for row in decisions)


def test_model_rotation_places_every_model_in_every_seat(tmp_path: Path):
    spec = StrategyExperimentSpec("four_in_a_row", (2,), ("alphabeta", "heuristic", "random"))
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="rotations")
    mixed = [lineup for name, lineup in runner._model_lineups(2) if name.startswith("mixed")]
    for seat in range(2):
        assert {lineup[seat] for lineup in mixed} == set(spec.model_keys)


def test_hidden_information_features_are_actor_safe():
    schotten = SchottenTottenGame(seed=7)
    schotten_state = schotten.initial_state()
    schotten_features = get_strategy_adapter("schotten_totten").state_features(
        schotten, schotten_state, 0
    )
    assert not any("opponent_hand" in key for key in schotten_features)
    assert "own_hand_mean_value" in schotten_features
    schotten_changed = schotten.clone_state(schotten_state)
    schotten_changed.hands[1] = []
    assert (
        get_strategy_adapter("schotten_totten").state_features(schotten, schotten_changed, 0)
        == schotten_features
    )

    odin = OdinGame(num_players=3, seed=7)
    odin_state = odin.initial_state()
    odin_features = get_strategy_adapter("odin").state_features(odin, odin_state, 0)
    assert not any("opponent_hand" in key for key in odin_features)
    assert "own_hand_size" in odin_features
    odin_changed = odin.clone_state(odin_state)
    odin_changed.hands[1] = []
    assert get_strategy_adapter("odin").state_features(odin, odin_changed, 0) == odin_features


@pytest.mark.parametrize(
    ("game_key", "player_count"),
    [
        ("four_in_a_row", 2),
        ("schotten_totten", 2),
        ("kingdomino", 2),
        ("kingdomino", 3),
        ("kingdomino", 4),
        ("odin", 2),
        ("odin", 3),
        ("odin", 4),
        ("odin", 5),
        ("odin", 6),
        ("checkers", 2),
    ],
)
def test_native_variant_adapters_emit_json_safe_features(game_key: str, player_count: int):
    game = make_game(game_key, num_players=player_count, seed=19)
    state = game.initial_state()
    adapter = get_strategy_adapter(game_key)
    actor = game.current_player(state)
    state_features = adapter.state_features(game, state, actor)
    action = game.legal_actions(state)[0]
    action_features = adapter.action_features(game, state, actor, action)
    json.dumps(state_features)
    json.dumps(action_features)


def test_checkers_action_round_trips_through_json():
    game = make_game("checkers", num_players=2, seed=19)
    state = game.initial_state()
    adapter = get_strategy_adapter("checkers")
    action = game.legal_actions(state)[0]
    encoded = json.loads(json.dumps(adapter.safe_action(action)))
    assert encoded == adapter.safe_action(action)


def test_statistics_recover_known_paired_effect():
    blocks = {f"seed-{index}": [0.25, 0.15] for index in range(20)}
    effect, low, high = paired_cluster_bootstrap(blocks, samples=500, seed=3)
    assert effect == pytest.approx(0.2)
    assert low is None and high is None  # Degenerate block sample has no estimable uncertainty.
    wilson_low, wilson_high = wilson_interval(60, 100)
    assert wilson_low < 0.6 < wilson_high


def test_clustered_correlation_has_match_level_uncertainty_with_one_model():
    clusters = {
        "heuristic@tournament": {
            f"match-{index}": [
                (float(index % 4), float(index % 2)),
                (float(index % 4 + 1), float(index % 2)),
                (float(index % 4 + 2), float(index % 2)),
            ]
            for index in range(20)
        }
    }
    effect, low, high, p_value, models = stratified_cluster_correlation(
        clusters, samples=200, seed=7
    )
    assert models.keys() == {"heuristic@tournament"}
    assert low < high
    assert low <= effect <= high
    assert p_value is None  # Percentile bootstrap does not supply a hypothesis test.


def test_strategy_routes_are_registered(tmp_path: Path):
    del tmp_path
    paths = {route.path for route in interface_app.routes}
    assert "/analysis" in paths
    assert "/api/strategy/runs" in paths
    assert "/api/strategy/runs/{run_id}" in paths
    assert "/api/strategy/compare" in paths


def test_tiny_runner_builds_all_four_map_views_and_provenance(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=2,
        metadata={"intervention_blocks": 2},
    )
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="tiny")
    payload = runner.run()

    assert payload["summary"]["observational_matches"] == 2
    assert payload["summary"]["intervention_matches"] > 0
    assert set(payload["maps"]) == {
        "observed",
        "standardized",
        "causal",
        "causal_standardized",
        "difference",
    }
    assert payload["maps"]["observed"]
    assert payload["maps"]["causal"]
    causal_by_key = {
        (row["player_count"], row["model"], row["map_bin"]): row
        for row in payload["maps"]["causal"]
    }
    for standardized in payload["maps"]["causal_standardized"]:
        model = next(iter(standardized["models"]))
        source = causal_by_key[(standardized["player_count"], model, standardized["map_bin"])]
        assert standardized["ci_low"] == source["ci_low"]
        assert standardized["ci_high"] == source["ci_high"]
    assert payload["bias"]["distributions"]
    assert payload["claims"]
    assert payload["feature_schema"]
    assert payload["outcome_schema"]["primary"]["key"] == "win_share"
    assert payload["bias"]["score"] is None
    assert payload["bias"]["available"] is False
    summary_text = (tmp_path / "tiny" / "summary.md").read_text(encoding="utf-8")
    assert "**Bottom line:**" in summary_text
    assert "percentage points" in summary_text
    assert "paired seed/deal blocks" in summary_text
    assert "does not establish a general strategy recommendation" in summary_text
    assert all("top_rank_rate" in row for row in payload["maps"]["observed"])
    assert payload["run"]["status"] == "complete"
    json.loads((tmp_path / "tiny" / "manifest.json").read_text(encoding="utf-8"))
    assert json.loads((tmp_path / "tiny" / "integrity.json").read_text(encoding="utf-8"))[
        "run_sqlite_sha256"
    ]

    with StrategyStore(tmp_path / "tiny" / "run.sqlite") as store:
        rebuilt = analyze_store(store)
        matches = store.rows("SELECT match_id FROM matches")
        sections = {row["section"] for row in store.rows("SELECT section FROM aggregates")}
        assert {
            "summary",
            "outcome_schema",
            "outcomes",
            "executive_summary",
            "feature_schema",
            "maps",
            "bias",
            "claims",
        }.issubset(sections)
        assert all(replay_match(store, row["match_id"]).verified for row in matches)
    assert rebuilt["summary"] == payload["summary"]
    catalog_payload = StrategyCatalog(tmp_path).get_run("tiny")
    assert catalog_payload["integrity"]["verified"] is True
    verification = StrategyCatalog(tmp_path).verify_run("tiny")
    assert verification["verified"] is True
    assert verification["replayed_matches"] == verification["total_matches"]


def test_runner_compares_budget_profiles_without_false_robust_claim(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=1,
        comparison_profiles=("interactive",),
        interventions=False,
        metadata={"intervention_blocks": 1},
    )
    payload = StrategyRunner(spec, output_dir=tmp_path, run_id="budgets").run()
    assert payload["summary"]["profiles"] == ["interactive", "tournament"]
    assert payload["summary"]["matches"] == 2
    assert all(claim["status"] != "robust" for claim in payload["claims"])


def test_interrupted_run_resumes_without_repeating_completed_matches(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=2,
        interventions=False,
    )
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="resume")
    first = runner.run()
    with StrategyStore(tmp_path / "resume" / "run.sqlite") as store:
        match_ids = [row["match_id"] for row in store.rows("SELECT match_id FROM matches")]
        store.set_run_status("resume", "failed")

    resumed = runner.run(resume=True)
    with StrategyStore(tmp_path / "resume" / "run.sqlite") as store:
        resumed_ids = [row["match_id"] for row in store.rows("SELECT match_id FROM matches")]
    assert resumed["summary"] == first["summary"]
    assert resumed_ids == match_ids


def test_completed_strategy_artifact_cannot_be_resumed(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=1,
        interventions=False,
    )
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="immutable")
    runner.run()
    with pytest.raises(ValueError, match="immutable"):
        runner.run(resume=True)


def test_precision_stopping_respects_minimum_games(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=10,
        interventions=False,
        stopping_min_games=2,
        target_ci_half_width=100.0,
    )
    payload = StrategyRunner(spec, output_dir=tmp_path, run_id="early-stop").run()
    from strategy.runner import _is_holdout

    with StrategyStore(tmp_path / "early-stop" / "run.sqlite") as store:
        rows = store.rows("SELECT seed,holdout FROM matches")
    assert {row["seed"] for row in rows if row["holdout"]} == {
        spec.seed + index
        for index in range(10)
        if _is_holdout(spec.seed + index, spec.holdout_fraction)
    }
    assert sum(not row["holdout"] for row in rows) >= spec.stopping_min_games
    assert payload["summary"]["matches"] < 10


def test_precision_stopping_uses_exact_configuration_prefix(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        interventions=False,
        stopping_min_games=2,
        target_ci_half_width=100.0,
    )
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="prefix")
    with _new_store(tmp_path / "prefix.sqlite", spec) as store:
        for index, configuration in enumerate(("self_random", "selfXrandom")):
            match_id = f"match-{index}"
            store.add_match(
                match_id=match_id,
                run_id="test-run",
                game_key="four_in_a_row",
                player_count=2,
                seed=index,
                block_key=f"p2:{configuration}:tournament:seed{index}",
                model_by_seat={0: "random", 1: "random"},
                holdout=False,
            )
            store.complete_match(
                match_id,
                SimpleNamespace(
                    winner=0,
                    rewards={0: 1.0, 1: -1.0},
                    num_turns=1,
                    terminated_cleanly=True,
                ),
            )
        assert not runner._precision_reached(store, 2, "self_random", "tournament", 2)


def test_causal_precision_stopping_uses_paired_treatment_effects(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        stopping_min_games=2,
        target_ci_half_width=0.01,
        metadata={"treatments": ["column:3"]},
    )
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="causal-stop")
    with _new_store(tmp_path / "causal.sqlite", spec) as store:
        for block in range(2):
            for treatment, reward in (("column:3", 1.0), ("column:2", 0.0)):
                match_id = f"match-{block}-{treatment}"
                store.add_match(
                    match_id=match_id,
                    run_id="test-run",
                    game_key="four_in_a_row",
                    player_count=2,
                    seed=block,
                    block_key=f"p2:self:random:tournament:seed{block}:group:opening_map",
                    model_by_seat={0: "random", 1: "random"},
                    holdout=False,
                    intervention=True,
                    treatment=treatment,
                    treatment_player=0,
                )
                store.complete_match(
                    match_id,
                    SimpleNamespace(
                        winner=0 if reward else 1,
                        rewards={0: reward, 1: 1.0 - reward},
                        num_turns=1,
                        terminated_cleanly=True,
                    ),
                )
        assert not runner._precision_reached(store, 2, "self:random", "tournament", 2)


def test_catalog_compares_multiple_immutable_runs(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=1,
        interventions=False,
    )
    StrategyRunner(spec, output_dir=tmp_path, run_id="first").run()
    StrategyRunner(spec, output_dir=tmp_path, run_id="second").run()
    comparison = StrategyCatalog(tmp_path).compare_runs(["first", "second", "first"])
    assert comparison["run_ids"] == ["first", "second"]
    assert comparison["game_key"] == "four_in_a_row"
    assert {row["run_id"] for row in comparison["initiative"]} == {"first", "second"}
    assert all(run["integrity"]["verified"] for run in comparison["runs"])


def test_seeded_runs_are_reproducible_across_artifact_ids(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=2,
        interventions=False,
    )
    first = StrategyRunner(spec, output_dir=tmp_path, run_id="repro-a").run()
    second = StrategyRunner(spec, output_dir=tmp_path, run_id="repro-b").run()
    for section in (
        "summary",
        "initiative",
        "maps",
        "strategy_families",
        "bias",
        "claims",
    ):
        assert first[section] == second[section]


def test_source_fingerprint_is_independent_of_current_directory(tmp_path: Path, monkeypatch):
    expected = _source_fingerprint("four_in_a_row")
    monkeypatch.chdir(tmp_path)
    assert _source_fingerprint("four_in_a_row") == expected


def test_integrity_manifest_rejects_paths_outside_artifact(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=1,
        interventions=False,
    )
    StrategyRunner(spec, output_dir=tmp_path, run_id="unsafe-integrity").run()
    integrity_path = tmp_path / "unsafe-integrity" / "integrity.json"
    integrity_path.write_text(json.dumps({"files": {"../outside": "not-a-hash"}}), encoding="utf-8")
    report = StrategyCatalog(tmp_path).get_run("unsafe-integrity")["integrity"]
    assert report["verified"] is False
    assert report["files"]["../outside"]["reason"] == "unsupported integrity path"


def test_legacy_store_migration_adds_strategy_observation_columns(tmp_path: Path):
    spec = StrategyExperimentSpec("four_in_a_row", (2,), ("random",))
    path = tmp_path / "legacy.sqlite"
    with _new_store(path, spec) as store:
        store.connection.execute("ALTER TABLE matches DROP COLUMN profile")
        store.connection.execute("ALTER TABLE matches DROP COLUMN treatment_action_json")
        store.connection.execute("ALTER TABLE matches DROP COLUMN treatment_actions_json")
        store.connection.execute("ALTER TABLE decisions DROP COLUMN legal_actions_json")
        store.connection.execute("ALTER TABLE decisions DROP COLUMN post_state_features_json")
        store.connection.execute("UPDATE run SET schema_version=1")
        store.connection.commit()
        assert store.migrate() == (1, 6)
        match_columns = {row[1] for row in store.connection.execute("PRAGMA table_info(matches)")}
        decision_columns = {
            row[1] for row in store.connection.execute("PRAGMA table_info(decisions)")
        }
        assert {
            "profile",
            "state_metrics_json",
            "treatment_action_json",
            "treatment_actions_json",
        }.issubset(match_columns)
        assert {"legal_actions_json", "post_state_features_json"}.issubset(decision_columns)
        assert store.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='aggregates'"
        ).fetchone()
