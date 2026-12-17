"""Regression coverage from tests/test_followup_acceptance.py at 11ff0c4."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from interface.server import create_app
from strategy.analysis import analyze_store, persist_analysis
from strategy.runner import StrategyRunner
from strategy.service import StrategyCatalog
from strategy.sharding import plan_parallel_shards
from strategy.store import StrategyStore
from strategy.types import StrategyExperimentSpec


@pytest.mark.parametrize(
    "game,players", [("four_in_a_row", 2), ("checkers", 2), ("kingdomino", 3), ("odin", 4)]
)
def test_shard_count_preserves_parent_assignments(game, players):
    spec = StrategyExperimentSpec(game, (players,), ("random",), games_per_configuration=100)
    schedules = []
    for count in (1, 2, 4):
        shards = plan_parallel_shards(
            spec, total_games=120, run_id="same-plan", shards_per_player_count=count
        )
        assert sum(shard.expected_matches for shard in shards) == 120
        schedules.append(
            [
                (
                    seed,
                    held,
                    intervention,
                    StrategyRunner(shard.spec)._opening_arms(players, seed) if intervention else [],
                )
                for shard in shards
                for seed, held, intervention in StrategyRunner(shard.spec)._seed_plan()
            ]
        )
    assert schedules[0] == schedules[1] == schedules[2]


def test_parallel_precision_rejected_before_any_work(tmp_path):
    from strategy.sharding import run_parallel_strategy

    spec = StrategyExperimentSpec("four_in_a_row", (2,), ("random",), target_ci_half_width=0.1)
    with pytest.raises(ValueError, match="precision stopping"):
        run_parallel_strategy(spec, total_games=120, run_id="no-start", output_dir=tmp_path)
    assert not (tmp_path / "no-start").exists()


class EvidenceRunner(StrategyRunner):
    """Supply deterministic variable outcomes while retaining real planning/finalization."""

    def _run_one(
        self,
        store,
        player_count,
        model_by_seat,
        profile_name,
        seed,
        block_key,
        holdout,
        *,
        intervention=False,
        treatment=None,
        forced_actions=(),
    ):
        match_id = self._match_id(
            player_count, model_by_seat, profile_name, seed, intervention, treatment
        )
        store.add_match(
            match_id=match_id,
            run_id=self.run_id,
            game_key=self.spec.game_key,
            player_count=player_count,
            seed=seed,
            block_key=block_key,
            profile=profile_name,
            model_by_seat=model_by_seat,
            holdout=holdout,
        )
        value = 0.7 if seed % 2 else 0.9
        store.complete_match(
            match_id,
            SimpleNamespace(
                winner=0, rewards={0: value, 1: 1 - value}, num_turns=0, terminated_cleanly=True
            ),
        )


@pytest.mark.slow
def test_public_finalization_freezes_claims_and_filters_cannot_requalify(tmp_path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("mcts_trunc_8_fast", "heuristic"),
        comparison_profiles=("legacy_batch",),
        games_per_configuration=160,
        interventions=False,
        holdout_fraction=0.5,
        stopping_min_games=30,
    )
    runner = EvidenceRunner(spec, output_dir=tmp_path, run_id="confirmed")
    result = runner.run()
    assert result["finalization"]["complete"]
    assert result["claims"][0]["status"] == "robust"
    expected = len({seed for seed, held, _ in runner._seed_plan() if not held})
    assert result["claims"][0]["sample_size"] == expected
    catalog = StrategyCatalog(tmp_path)
    assert catalog.get_run("confirmed")["claims"] == result["claims"]
    with StrategyStore(runner.store_path) as store:
        before = store.rows("SELECT claim_json FROM claims")
        assert analyze_store(store)["claims"] == result["claims"]
        filtered = analyze_store(store, player_count=2)
        assert all(claim["status"] != "robust" for claim in filtered["claims"])
        assert store.rows("SELECT claim_json FROM claims") == before
        store.set_run_status("confirmed", "failed")
        assert all(claim["status"] != "robust" for claim in analyze_store(store)["claims"])
        store.connection.execute(
            "DELETE FROM matches WHERE match_id=(SELECT match_id FROM matches LIMIT 1)"
        )
        store.connection.commit()
        with pytest.raises(ValueError, match="schedule"):
            persist_analysis(store, finalize=True)
        assert store.rows("SELECT claim_json FROM claims") == before


def test_historical_artifacts_remain_readable_without_current_reanalysis(tmp_path):
    spec = StrategyExperimentSpec(
        "four_in_a_row", (2,), ("random",), games_per_configuration=2, interventions=False
    )
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="history")
    runner.run()
    with StrategyStore(runner.store_path) as store:
        store.connection.execute("UPDATE run SET provenance_json='{}'")
        store.connection.commit()
    catalog = StrategyCatalog(tmp_path)
    before = runner.store_path.read_bytes()
    assert catalog.get_run("history")["historical"]
    with pytest.raises(ValueError, match="historical"):
        catalog.get_run("history", phase="play")
    with pytest.raises(ValueError, match="historical"):
        catalog.compare_runs(["history"])
    assert not catalog.verify_run("history")["verified"]
    (runner.run_dir / "analysis.json").unlink()
    assert catalog.get_run("history")["historical"]
    assert not catalog.get_run("history")["claims"]
    assert catalog.list_runs()[0]["run_id"] == "history"
    assert runner.store_path.read_bytes() == before
    with TestClient(create_app(strategy_dir=tmp_path)) as client:
        assert client.get("/api/strategy/runs/history?phase=play").status_code == 400


@pytest.mark.slow
def test_real_api_filters_player_counts_and_marks_exploration(tmp_path, monkeypatch):
    from agents.random_agent import RandomAgent

    # This fixture tests API scope across labels; agent strength is exercised elsewhere.
    monkeypatch.setattr(
        "strategy.runner.create_agent", lambda *args, **kwargs: RandomAgent(seed=kwargs.get("seed"))
    )
    spec = StrategyExperimentSpec(
        "odin",
        (2, 3),
        ("random", "heuristic"),
        games_per_configuration=2,
        comparison_profiles=("interactive",),
        interventions=False,
    )
    StrategyRunner(spec, output_dir=tmp_path, run_id="scope").run()
    with TestClient(create_app(strategy_dir=tmp_path)) as client:
        payload = client.get(
            "/api/strategy/runs/scope?player_count=3&model=random&profile=interactive"
        ).json()
    assert payload["filter_scope"]["player_count"] == 3
    assert payload["summary"]["player_counts"] == [3]
    assert payload["summary"]["profiles"] == ["interactive"]
    assert payload["summary"]["matches"] > 0
    assert payload["summary"]["models"] == ["random"]
    assert all(row["model"] == "random@interactive" for row in payload["outcomes"])
    assert all(claim["status"] != "robust" for claim in payload["claims"])
    assert all(row["player_count"] == 3 for row in payload["maps"]["observed"])


def test_unavailable_planned_treatments_stay_in_fdr_family():
    from strategy.analysis import _mark_fdr

    small = [{"p_value": 0.02}]
    _mark_fdr(small, family_size=1)
    assert small[0]["significant_fdr"]
    full = [{"p_value": 0.02}]
    _mark_fdr(full, family_size=10)
    assert not full[0]["significant_fdr"]


@pytest.mark.slow
def test_profile_names_do_not_create_independent_budgets(tmp_path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("alphabeta", "heuristic"),
        comparison_profiles=("interactive",),
        games_per_configuration=160,
        interventions=False,
        holdout_fraction=0.5,
        stopping_min_games=30,
    )
    result = EvidenceRunner(spec, output_dir=tmp_path, run_id="aliases").run()
    assert result["finalization"]["complete"]
    assert not result["run"]["provenance"]["evidence_policy"]["distinct_budgets"]
    assert result["claims"][0]["status"] != "robust"
    assert result["summary"]["excluded_alias_matches"] * 2 == result["summary"]["matches"]
    assert result["outcomes"] and all(
        row["model"].endswith("@tournament") for row in result["outcomes"]
    )
