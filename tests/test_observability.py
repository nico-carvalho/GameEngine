"""Contract tests for the ``Agent.last_search_stats`` / ``SearchStats`` API.

These nail down three invariants that the web shell's thinking
indicator and analysis CLIs rely on:

1. ``SearchStats`` is populated after every ``select_action`` on MCTS
   and AlphaBeta agents.
2. ``label``, ``iterations`` (MCTS) or ``extra["depth"]`` (AlphaBeta),
   ``elapsed_sec``, and ``principal_variation[0]`` are all non-empty.
3. Non-search agents (Random, Heuristic) default to ``None`` — the
   shell uses this as the "no stats to display" sentinel.
"""

from __future__ import annotations

from agents.defaults import make_mcts, make_random
from agents.tree_search_agent import AlphaBetaAgent
from games.registry import make_game


def test_mcts_last_search_stats_populated() -> None:
    game = make_game("schotten_totten", seed=1)
    agent = make_mcts(iterations=10)
    state = game.initial_state()
    action = agent.select_action(game, state)

    stats = agent.last_search_stats()
    assert stats is not None
    assert stats.label == agent.label
    assert stats.iterations == 10
    assert stats.elapsed_sec >= 0.0
    assert stats.principal_variation
    assert stats.principal_variation[0] == action


def test_alphabeta_last_search_stats_populated() -> None:
    game = make_game("schotten_totten", seed=1)
    agent = AlphaBetaAgent(depth=2)
    state = game.initial_state()
    action = agent.select_action(game, state)

    stats = agent.last_search_stats()
    assert stats is not None
    assert stats.label == agent.label
    assert stats.extra["depth"] == 2
    assert stats.extra["algo"] == "alphabeta"
    assert stats.elapsed_sec >= 0.0
    assert stats.principal_variation and stats.principal_variation[0] == action


def test_random_agent_has_no_search_stats_by_default() -> None:
    """Base ``Agent`` returns ``None`` — shell uses this as the sentinel."""
    agent = make_random()
    assert agent.last_search_stats() is None


def test_mcts_tree_reuse_refused_on_imperfect_info_by_default() -> None:
    """C4 (REFACTOR.md): without ``allow_imperfect_reuse`` we fall back
    to a fresh tree every call on Schotten Totten (IMPERFECT_INFORMATION).
    """
    from agents.mcts_agent import MCTSAgent
    from engine.game import GameType

    game = make_game("schotten_totten", seed=1)
    assert GameType.IMPERFECT_INFORMATION in game.game_type

    agent = MCTSAgent(iterations=5, reuse_tree=True)
    assert agent._check_tree_reuse_allowed(game) is False

    agent_opt_in = MCTSAgent(
        iterations=5, reuse_tree=True, allow_imperfect_reuse=True
    )
    assert agent_opt_in._check_tree_reuse_allowed(game) is True


def test_mcts_tree_reuse_enabled_on_perfect_info() -> None:
    from agents.mcts_agent import MCTSAgent
    from engine.game import GameType

    game = make_game("kingdomino", num_players=2, seed=1)
    assert GameType.PERFECT_INFORMATION in game.game_type

    agent = MCTSAgent(iterations=5, reuse_tree=True)
    assert agent._check_tree_reuse_allowed(game) is True
