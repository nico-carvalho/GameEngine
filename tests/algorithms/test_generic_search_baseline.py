"""Generic search baseline contracts across registered games."""

from __future__ import annotations

import pytest

from agents.belief_alphabeta_agent import BeliefAlphaBetaAgent
from agents.defaults import AgentProfile, make_alphabeta
from agents.determinization import DeterminizationWrapper, wrap_if_imperfect
from agents.heuristic_agent import HeuristicAgent
from agents.is_puct_agent import InformationSetPUCTAgent
from agents.mcts_agent import MCTSAgent
from algorithms.search_guidance import GameSearchGuidance
from engine.game import GameType
from experiments.benchmark import Benchmark
from games.four_in_a_row.game import FourInARowGame
from games.odin.game import OdinGame
from games.schotten_totten.game import SchottenTottenGame
from tests.support.registry import game_cases

ALL_GAMES = [(key, factory, options) for key, factory, options, _ in game_cases()]


def _small_agents():
    return [
        ("alphabeta", lambda: None),
        ("mcts", lambda: MCTSAgent(iterations=2, max_rollout_depth=8, seed=1)),
        ("belief_alphabeta", lambda: BeliefAlphaBetaAgent(depth=1, num_worlds=1, seed=1)),
        (
            "is_puct",
            lambda: InformationSetPUCTAgent(
                iterations=2,
                max_rollout_depth=8,
                rollout_truncation_depth=2,
                seed=1,
            ),
        ),
    ]


def _build_agent(name, factory, game):
    if name == "alphabeta":
        agent = make_alphabeta(game=game, depth=1)
    else:
        agent = factory()
    return wrap_if_imperfect(agent, game, num_worlds=1, seed=3)


@pytest.mark.parametrize("game_name,game_cls,kwargs", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
@pytest.mark.parametrize("agent_name,factory", _small_agents(), ids=[a[0] for a in _small_agents()])
def test_search_agents_return_legal_moves_across_games(
    game_name, game_cls, kwargs, agent_name, factory
):
    game = game_cls(**kwargs)
    state = game.initial_state()
    agent = _build_agent(agent_name, factory, game)

    action = agent.select_action(game, state)

    assert action in game.legal_actions(state)
    stats = agent.last_search_stats()
    assert stats is not None
    assert stats.elapsed_sec >= 0.0
    assert stats.principal_variation == [action]
    result = stats.extra.get("search_result")
    if result is not None:
        assert set(result.action_scores) == set(game.legal_actions(state))


@pytest.mark.parametrize("game_name,game_cls,kwargs", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
def test_alphabeta_stats_report_baseline_fields(game_name, game_cls, kwargs):
    game = game_cls(**kwargs)
    state = game.initial_state()
    agent = make_alphabeta(game=game, depth=1)
    agent = wrap_if_imperfect(agent, game, num_worlds=1, seed=4)

    action = agent.select_action(game, state)
    stats = agent.last_search_stats()

    assert action in game.legal_actions(state)
    assert stats is not None
    assert stats.extra["chosen_action"] == action
    assert stats.extra["completed_depth"] >= 1
    assert stats.extra["node_count"] > 0
    assert "timed_out" in stats.extra
    assert "tt_hits" in stats.extra
    assert "tt_stores" in stats.extra
    result = stats.extra["search_result"]
    assert set(result.action_scores) == set(game.legal_actions(state))


def test_alphabeta_profile_time_budget_turns_on_iterative_deepening():
    profile = AgentProfile(
        name="test-budgeted",
        mcts_iterations=2,
        pimc_worlds=1,
        alphabeta_time_limit_sec=0.05,
    )
    game = FourInARowGame(seed=0)
    state = game.initial_state()
    agent = make_alphabeta(game=game, depth=4, profile=profile)

    action = agent.select_action(game, state)
    stats = agent.last_search_stats()

    assert action in game.legal_actions(state)
    assert stats is not None
    assert stats.extra["search_result"].metadata["algo"] == "alphabeta_iterative"
    assert stats.extra["completed_depth"] >= 1


@pytest.mark.parametrize("game_name,game_cls,kwargs", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
def test_is_puct_uses_information_state_key_not_state_key(game_name, game_cls, kwargs):
    game = game_cls(**kwargs)
    state = game.initial_state()
    agent = InformationSetPUCTAgent(
        iterations=2,
        max_rollout_depth=8,
        rollout_truncation_depth=2,
        seed=2,
    )

    action = agent.select_action(game, state)
    result = agent.last_search_result()

    assert action in game.legal_actions(state)
    assert result is not None
    assert result.metadata["information_state_key"] == (
        game.current_player(state),
        game.information_state_key(state, game.current_player(state)),
    )


@pytest.mark.parametrize(
    "game_cls,kwargs",
    [
        (SchottenTottenGame, {"seed": 5}),
        (OdinGame, {"num_players": 2, "seed": 5}),
        *[
            pytest.param(factory, {"seed": 5}, id=key)
            for key, factory, options in ALL_GAMES
            if key not in {"schotten_totten", "odin"}
            and GameType.IMPERFECT_INFORMATION in factory(**options).game_type
        ],
    ],
)
def test_belief_samples_preserve_public_observation(game_cls, kwargs):
    game = game_cls(**kwargs)
    state = game.initial_state()
    player_id = game.current_player(state)
    belief = game.belief_model(state, player_id)
    public_observation = game.observation(state, player_id)

    for sample in belief.samples(3):
        assert game.observation(sample.state, player_id) == public_observation
        assert set(game.legal_actions(sample.state)) == set(game.legal_actions(state))


def test_default_search_guidance_uses_generic_game_hooks():
    game = FourInARowGame(seed=0)
    state = game.initial_state()
    actions = game.legal_actions(state)
    guidance = GameSearchGuidance()

    priors = guidance.priors(game, state, game.current_player(state), actions)
    rewards = guidance.leaf_rewards(game, state)

    assert set(priors) == set(actions)
    assert sum(priors.values()) == pytest.approx(1.0)
    assert set(rewards) == set(range(game.num_players))
    assert all(0.0 <= reward <= 1.0 for reward in rewards.values())


def test_is_puct_time_budget_reports_timeout():
    game = SchottenTottenGame(seed=42)
    state = game.initial_state()
    agent = InformationSetPUCTAgent(
        iterations=10_000,
        time_limit_sec=0.001,
        max_rollout_depth=8,
        rollout_truncation_depth=2,
        seed=1,
    )

    action = agent.select_action(game, state)
    result = agent.last_search_result()

    assert action in game.legal_actions(state)
    assert result is not None
    assert result.simulation_count < 10_000
    assert result.metadata["timed_out"] is True


def test_non_handling_agents_are_wrapped_on_imperfect_information_games():
    game = SchottenTottenGame(seed=42)

    wrapped = wrap_if_imperfect(MCTSAgent(iterations=1), game, num_worlds=1)

    assert GameType.IMPERFECT_INFORMATION in game.game_type
    assert isinstance(wrapped, DeterminizationWrapper)


def test_small_benchmark_smoke_for_representative_games():
    odin_game = OdinGame(num_players=2, point_limit=5, seed=1)
    cases = [
        (
            FourInARowGame(seed=1),
            {
                "Heuristic": HeuristicAgent(label="Heuristic"),
                "MCTS": MCTSAgent(iterations=1, max_rollout_depth=6, label="MCTS", seed=1),
            },
        ),
        (
            SchottenTottenGame(seed=1),
            {
                "BeliefAlphaBeta": BeliefAlphaBetaAgent(
                    depth=1,
                    num_worlds=1,
                    label="BeliefAlphaBeta",
                    seed=1,
                ),
                "IS-PUCT": InformationSetPUCTAgent(
                    iterations=1,
                    max_rollout_depth=6,
                    rollout_truncation_depth=2,
                    label="IS-PUCT",
                    seed=1,
                ),
            },
        ),
        (
            odin_game,
            {
                "Heuristic": wrap_if_imperfect(
                    HeuristicAgent(label="Heuristic"),
                    odin_game,
                    num_worlds=1,
                ),
                "AlphaBeta": wrap_if_imperfect(
                    make_alphabeta(game=odin_game, depth=1, label="AlphaBeta"),
                    odin_game,
                    num_worlds=1,
                ),
            },
        ),
    ]

    for game, agents in cases:
        metrics = Benchmark(game=game, agents=agents, num_games=1, verbose=False).run()
        assert set(metrics) == set(agents)
        assert all(metric.total_games == 1 for metric in metrics.values())
