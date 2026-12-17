from __future__ import annotations

import time

import pytest

from agents.defaults import make_heuristic
from agents.solitaire_heuristic_agent import SolitaireHeuristicAgent
from games.solitaire.cards import Card
from games.solitaire.game import (
    SolitaireGame,
)
from games.solitaire.state import (
    SolitaireAction,
    TableauCard,
)
from tests.support.solitaire import _empty_state


def test_heuristic_forces_only_provably_safe_foundation_progress():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("spades", 9)]
    state.waste = [Card("hearts", 1)]
    actions = game.legal_actions(state)

    assert game.heuristic_forced_action(state, 0, actions) == SolitaireAction("WASTE_TO_FOUNDATION")

    state.waste = [Card("hearts", 3)]
    state.foundations["hearts"] = [Card("hearts", 1), Card("hearts", 2)]
    state.invalidate_key_caches()
    actions = game.legal_actions(state)
    assert game.heuristic_forced_action(state, 0, actions) is None

    state.foundations["clubs"] = [Card("clubs", 1), Card("clubs", 2)]
    state.foundations["spades"] = [Card("spades", 1), Card("spades", 2)]
    state.invalidate_key_caches()
    actions = game.legal_actions(state)
    assert game.heuristic_forced_action(state, 0, actions) == SolitaireAction("WASTE_TO_FOUNDATION")


def test_solitaire_heuristic_cycle_rejection_and_bounded_lru_table():
    game = SolitaireGame()
    state = _empty_state()
    state.tableau[0] = [TableauCard(Card("spades", 13), True)]
    action = SolitaireAction("TABLEAU_TO_TABLEAU", source_col=0, target_col=1, count=1)
    agent = SolitaireHeuristicAgent(table_size=2)
    agent._generation = 1
    agent._deadline = time.perf_counter() + 1.0
    before = state.to_tuple()

    value = agent._root_action_value(
        game,
        state,
        0,
        action,
        0.5,
        {state.canonical_public_position_key()},
    )

    assert value == -1.0
    assert agent._cycles == 1
    assert state.to_tuple() == before

    agent._store(("first",), 0.1, None, 1)
    agent._store(("second",), 0.2, None, 1)
    agent._store(("third",), 0.3, None, 1)
    assert len(agent._tt) == 2
    assert ("first",) not in agent._tt
    agent.reset()
    assert not agent._tt


def test_solitaire_heuristic_tt_reuses_current_generation_state():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("clubs", 7)]
    agent = SolitaireHeuristicAgent()
    agent._generation = 1
    agent._deadline = time.perf_counter() + 1.0
    path = {state.canonical_public_position_key()}

    first, _ = agent._search_state(game, state, 0, 1, path)
    second, _ = agent._search_state(game, state, 0, 1, path)

    assert second == pytest.approx(first)
    assert agent._tt_hits == 1


def test_default_solitaire_heuristic_scores_full_root_before_safe_propagation():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("spades", 9)]
    state.waste = [Card("hearts", 1)]
    agent = make_heuristic(game)
    legal = game.legal_actions(state)

    action = agent.select_action(game, state)
    stats = agent.last_search_stats()

    assert isinstance(agent, SolitaireHeuristicAgent)
    assert action == SolitaireAction("WASTE_TO_FOUNDATION")
    assert stats is not None
    assert stats.extra["selector_mode"] == "heuristic_evaluator"
    assert stats.extra["evaluated_actions"] == len(legal)
    assert stats.extra["lookahead_forced_action"] is True
