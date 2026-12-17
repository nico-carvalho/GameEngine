"""Check production constructors against the live session, including private seats."""

import pickle
from dataclasses import replace

import pytest

from agents.defaults import TOURNAMENT, VALID_AGENT_KEYS, AgentRequest, create_agent
from agents.profiles import INTERACTIVE, play_worlds
from cli.play_game import _create_seat_agent
from cli.run_arena import _seat
from experiments.parallel import AgentFactory, match_agents, seat_agent
from experiments.scoring_agents import keyed_agent_factory
from experiments.search_benchmarking import TOURNAMENT_SEARCH_PROFILE, resolved_agent_settings
from experiments.search_profile_runner import ProfileRequest
from games.registry import get_game_keys, make_game
from interface.game_session import build_session
from interface.registry import DEFAULT_AGENTS
from rl.learn.common.baselines import BASELINE_KEYS, make_baseline_agent


@pytest.mark.parametrize("key", get_game_keys())
@pytest.mark.parametrize("model", VALID_AGENT_KEYS)
def test_all_play_paths_use_gui_settings(key, model):
    assert set(VALID_AGENT_KEYS) == {
        name for name, spec in DEFAULT_AGENTS.items() if not spec.is_human
    }
    assert model in BASELINE_KEYS
    game = make_game(key, seed=19)
    gui = build_session(key, [model] + ["human"] * (game.num_players - 1), seed=19)
    expected = resolved_agent_settings(gui.agents[0], gui.game)
    request = AgentRequest(model, "tournament", TOURNAMENT)
    plan = ProfileRequest(key, model, 19, TOURNAMENT_SEARCH_PROFILE, play_worlds(game)).resolve()
    _, profiled = plan.build()
    paths = {
        "CLI": _create_seat_agent(model, game, 19),
        "arena": seat_agent(_seat(model), game, 19),
        "legacy": AgentFactory(model)(19, game=game),
        "worker": match_agents(game, [pickle.loads(pickle.dumps(request))], 19)[0],
        "tournament": request(19, game=game),
        "atlas": create_agent(model, game, context="atlas", profile=TOURNAMENT, seed=19),
        "profiler": profiled[plan.model_pid],
        "scoring": keyed_agent_factory(model, profile=TOURNAMENT_SEARCH_PROFILE)(game, 19),
        "course": make_baseline_agent(model, game=game, seed=19),
    }
    for source, agent in paths.items():
        assert resolved_agent_settings(agent, game, pimc_worlds=play_worlds(game)) == expected, (
            source
        )


def test_board_identity_and_time_override():
    settings = []
    for cols in (7, 8):
        game = make_game("four_in_a_row", cols=cols)
        agent = AgentRequest("alphabeta")(game=game)
        settings.append(resolved_agent_settings(agent, game)["game_identity"])
    assert settings[0] != settings[1]
    with pytest.raises(ValueError, match="time_limit"):
        AgentRequest("mcts", overrides=(("time_limit_sec", 0),))
    assert play_worlds("solitaire", 2) == 2


@pytest.mark.parametrize("key", ["solitaire", "solitaire_legacy"])
@pytest.mark.parametrize("profile", [INTERACTIVE, TOURNAMENT])
def test_explicit_profile_then_request_override_solitaire_defaults(key, profile):
    from agents.factory import make_alphabeta

    game = make_game(key)
    custom = replace(profile, alphabeta_time_limit_sec=0.005, pimc_worlds=7)
    assert make_alphabeta(game, profile=profile).time_limit_sec == 0.025
    assert make_alphabeta(game, profile=custom).time_limit_sec == 0.005
    assert make_alphabeta(game, profile=custom, time_limit_sec=0.01).time_limit_sec == 0.01
    assert play_worlds(game, profile=custom) == 7
    assert play_worlds(game, 2, profile=custom) == 2


def test_profile_worlds_and_explicit_experiments():

    from experiments.search_benchmarking import MATRIX_PROFILES, build_search_benchmark_agent

    assert TOURNAMENT_SEARCH_PROFILE.worlds("odin") == 20
    assert TOURNAMENT_SEARCH_PROFILE.worlds("solitaire") == 4
    for budget in MATRIX_PROFILES.values():
        assert budget.worlds("solitaire") == budget.worlds("odin") == 1
        assert budget.worlds("solitaire", 3) == 3
        assert not build_search_benchmark_agent(
            "mcts", game=make_game("four_in_a_row"), profile=budget, seed=19
        ).reuse_tree
    game = make_game("four_in_a_row")
    agent = build_search_benchmark_agent(
        "mcts",
        game=game,
        profile=replace(TOURNAMENT_SEARCH_PROFILE, mcts_iterations=41),
        reuse_tree=False,
        seed=19,
    )
    assert agent.iterations == 41 and not agent.reuse_tree
