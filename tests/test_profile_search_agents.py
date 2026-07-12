from cli.profile_search_agents import _profile_one
from experiments.search_benchmarking import MATRIX_PROFILES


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
