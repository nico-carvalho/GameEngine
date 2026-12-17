import json
import subprocess
import sys
from dataclasses import replace

import pytest

from agents.determinization import DeterminizationWrapper
from cli.profile_search_agents import _profile_one
from experiments.search_benchmarking import (
    MATRIX_PROFILES,
    build_search_benchmark_agent,
    collect_benchmark_provenance,
    resolved_agent_settings,
)
from experiments.search_profile_runner import ProfileRun, profile_run_to_jsonable
from games.registry import make_game
from tests.support.trace import TraceObserver


def test_profile_search_agents_smoke():
    run = _profile_one(
        game_key="four_in_a_row",
        model_key="heuristic",
        seed=7,
        top=5,
    )

    assert run.status == "ok"
    assert run.game == "four_in_a_row"
    assert run.model == "heuristic"
    assert run.profile_time_sec >= 0.0
    assert run.turns is not None
    assert run.top_cumulative
    assert run.top_self


def test_profile_search_agents_can_stop_after_one_model_move():
    run = _profile_one(
        game_key="schotten_totten",
        model_key="mcts",
        seed=7,
        top=3,
        max_model_moves=1,
        profile=MATRIX_PROFILES["tiny"],
    )

    assert run.status == "step_limit"
    assert run.model_moves == 1
    assert run.turns is not None


@pytest.mark.slow
@pytest.mark.parametrize("game_key,players", [("kingdomino", 3), ("odin", 4), ("solitaire", 1)])
@pytest.mark.parametrize("worlds", [1, 8])
def test_bounded_trace_matches_full_prefix(game_key, players, worlds):
    full, bounded = TraceObserver(), TraceObserver()
    kwargs = dict(
        game_key=game_key,
        num_players=players,
        model_key="random",
        seed=512,
        top=1,
        profile=MATRIX_PROFILES["tiny"],
        pimc_worlds=worlds,
    )
    result = _profile_one(**kwargs, observer=full)
    prefix = _profile_one(**kwargs, observer=bounded, max_model_moves=2)
    assert result.status in {"ok", "capped"}
    assert result.metadata["strength_result"] is (result.status == "ok")
    assert full.trace[: len(bounded.trace)] == bounded.trace
    assert prefix.model_moves == 2
    assert prefix.reward_model is None
    assert prefix.metadata["strength_result"] is False
    assert len(prefix.metadata["effective"]["agents"]) == players
    if game_key == "kingdomino":
        assert any(row[1] == "chance" for row in full.trace)


@pytest.mark.parametrize("key", ["solitaire", "solitaire_legacy", "four_in_a_row"])
def test_profile_caps_keep_timings_without_strength_result(key, monkeypatch):
    monkeypatch.setattr(type(make_game(key)), "max_game_length", property(lambda self: 1))
    run = _profile_one(game_key=key, model_key="random", seed=19, top=1)
    assert run.status == "capped" and run.turns == 1
    assert run.metadata["strength_result"] is False
    assert run.reward_model is run.reward_random is run.winner is None


@pytest.mark.slow
@pytest.mark.parametrize("model", ["alphabeta", "belief_alphabeta", "is_puct"])
@pytest.mark.parametrize("bounded", [False, True])
def test_effective_worlds_both_paths_without_double_wrapping(monkeypatch, model, bounded):
    import experiments.search_profile_runner as runner

    seen = []
    original = runner.wrap_if_imperfect

    def spy(agent, game, **kwargs):
        result = original(agent, game, **kwargs)
        if isinstance(result, DeterminizationWrapper):
            assert not isinstance(result.inner, DeterminizationWrapper)
        seen.append((agent, result, kwargs["num_worlds"]))
        return result

    monkeypatch.setattr(runner, "wrap_if_imperfect", spy)
    # The full path is observed at its boundary, keeping a search test short.
    if not bounded:

        def full(game, agents, **kwargs):
            assert kwargs["pimc_worlds"] == 8
            return runner._run_bounded_profile_match(
                game, agents, seed=kwargs["chance_seed"], max_model_moves=1, pimc_worlds=8
            )

        monkeypatch.setattr(runner, "run_match", full)
    run = _profile_one(
        game_key="odin",
        model_key=model,
        seed=7,
        top=1,
        max_model_moves=1 if bounded else None,
        pimc_worlds=8,
        profile=MATRIX_PROFILES["tiny"],
    )
    assert run.status == "step_limit"
    settings = run.metadata["effective"]["agents"][1]
    assert settings["outer_pimc_worlds"] == (8 if model == "alphabeta" else 0)
    assert all(worlds == 8 for _, _, worlds in seen)
    if model != "alphabeta":
        assert seen[1][0] is seen[1][1]


@pytest.mark.slow
@pytest.mark.multiprocess
def test_fresh_process_matrix_reordering_and_insertion(tmp_path):
    script = """
import json, sys
from tests.support.trace import TraceObserver
from experiments.search_profile_runner import profile_random_vs_model
from experiments.search_benchmarking import MATRIX_PROFILES
rows = {}
for game in json.loads(sys.argv[1]):
    for model in json.loads(sys.argv[2]):
        observer = TraceObserver()
        run = profile_random_vs_model(game_key=game, model_key=model, seed=812,
            top=1, max_model_moves=2, profile=MATRIX_PROFILES['tiny'], observer=observer)
        rows[game+':'+model] = [observer.trace, run.metadata['effective']['seeds']]
print(json.dumps(rows, sort_keys=True))
"""

    def run(games, models):
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-c", script, json.dumps(games), json.dumps(models)], text=True
            )
        )

    first = run(["four_in_a_row", "kingdomino"], ["random", "heuristic", "alphabeta"])
    second = run(["kingdomino", "odin", "four_in_a_row"], ["alphabeta", "heuristic", "random"])
    assert all(second[key] == value for key, value in first.items())


def test_invalid_profile_settings_fail_before_agent_work(monkeypatch):
    import experiments.search_profile_runner as runner

    monkeypatch.setattr(runner, "make_profile_model", lambda *a: pytest.fail("constructed agent"))
    for options in ({"num_players": 4}, {"pimc_worlds": 0}, {"max_model_moves": 0}):
        with pytest.raises(ValueError):
            _profile_one(game_key="four_in_a_row", model_key="random", seed=1, top=1, **options)


def test_source_provenance_tracks_dirty_content_excludes_outputs(tmp_path):
    source = tmp_path / "games" / "demo.py"
    source.parent.mkdir()
    source.write_text("first")
    before = collect_benchmark_provenance(tmp_path)
    (tmp_path / "secret.env").write_text("do not include")
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "result.json").write_text("output")
    assert collect_benchmark_provenance(tmp_path)["source_sha256"] == before["source_sha256"]
    source.write_text("dirty change")
    assert collect_benchmark_provenance(tmp_path)["source_sha256"] != before["source_sha256"]


def test_profile_old_constructor_and_json_remain_compatible():
    old = ProfileRun("four_in_a_row", "random", "Random", 1, "ok", 0.0, 0.0)
    payload = profile_run_to_jsonable(old)
    assert payload["metadata"] == {}
    assert payload["game"] == "four_in_a_row"
    json.dumps(payload, allow_nan=False)


def test_timed_model_metadata_is_honest():
    run = _profile_one(
        game_key="four_in_a_row",
        model_key="mcts_trunc_8_fast",
        seed=1,
        top=1,
        max_model_moves=1,
        profile=MATRIX_PROFILES["tiny"],
    )
    assert run.status == "step_limit"
    assert run.metadata["latency_instrumented"] is True
    assert run.metadata["effective"]["agents"][1]["time_limit_sec"] > 0


@pytest.mark.parametrize("flag,expected", [("--reuse-tree", True), ("--no-reuse-tree", False)])
def test_profiler_can_replay_explicit_cache_policy(tmp_path, monkeypatch, flag, expected):
    from cli import profile_search_agents

    path = tmp_path / "profile.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "profile",
            "--games",
            "four_in_a_row",
            "--models",
            "mcts",
            "--profile",
            "tiny",
            "--max-model-moves",
            "1",
            flag,
            "--output-json",
            str(path),
        ],
    )
    profile_search_agents.main()
    metadata = json.loads(path.read_text(encoding="utf-8"))[0]["metadata"]
    assert metadata["requested"]["profile"]["reuse_tree"] is expected
    assert metadata["effective"]["agents"][1]["tree_reuse_effective"] is expected


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_alpha_budget(value):
    with pytest.raises(ValueError):
        replace(MATRIX_PROFILES["tiny"], alphabeta_time_limit_sec=value)


def test_alpha_budget_consumers_and_config_identity():
    from agents.defaults import make_weighted_heuristic

    game = make_game("odin", seed=4)
    profile = replace(MATRIX_PROFILES["tiny"], alphabeta_time_limit_sec=0.01)
    for model in ("alphabeta", "belief_alphabeta", "is_puct", "mcts"):
        agent = build_search_benchmark_agent(model, game=game, profile=profile, seed=4)
        settings = resolved_agent_settings(agent, game, pimc_worlds=8)
        assert settings["alphabeta_time_limit_applies"] == (model == "alphabeta")
        assert settings["time_limit_sec"] == (0.01 if model == "alphabeta" else None)
    first = resolved_agent_settings(make_weighted_heuristic(game, {"x": 1}), game)
    second = resolved_agent_settings(make_weighted_heuristic(game, {"x": 2}), game)
    assert first["heuristic_configuration"]["sha256"] != second["heuristic_configuration"]["sha256"]


def test_batch_saves_error_and_success_and_returns_failure(monkeypatch, tmp_path):
    import cli.profile_search_agents as cli

    path = tmp_path / "profile.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "profile",
            "--games",
            "four_in_a_row",
            "--models",
            "random",
            "heuristic",
            "--output-json",
            str(path),
            "--display-top",
            "0",
        ],
    )

    def fake(**kwargs):
        if kwargs["model_key"] == "random":
            raise RuntimeError("construction failed")
        return ProfileRun("four_in_a_row", "heuristic", "Heuristic", 42, "step_limit", 0, 0)

    monkeypatch.setattr(cli, "profile_random_vs_model", fake)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert [row["status"] for row in json.loads(path.read_text())] == ["error", "step_limit"]
