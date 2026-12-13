"""Regression tests for Klondike solitaire."""

from __future__ import annotations

import json
import logging
import random
import time

import pytest

from agents.base import Agent
from agents.defaults import INTERACTIVE, create_agent, make_heuristic
from agents.determinization import wrap_if_imperfect
from agents.solitaire_heuristic_agent import SolitaireHeuristicAgent
from algorithms.mcts.search import MCTSNode, MCTSSearch
from algorithms.minimax.search import alphabeta_root_scores
from engine.action_policy import ActionPolicyMode, select_actions
from engine.environment import MatchResult
from experiments.match_runner import run_match
from games.solitaire.cards import SUITS, Card
from games.solitaire.game import (
    SolitaireGame,
    solitaire_action_priority,
    solitaire_dominance_actions,
)
from games.solitaire.rollout import heuristic_rollout_policy
from games.solitaire.state import (
    NUM_TABLEAU_COLUMNS,
    POSITION_REPEAT_LOSS_THRESHOLD,
    SolitaireAction,
    SolitaireState,
    TableauCard,
)
from interface.adapters.solitaire_view import SolitaireView


def _empty_state() -> SolitaireState:
    return SolitaireState(
        tableau=[[] for _ in range(NUM_TABLEAU_COLUMNS)],
        stock=[],
        waste=[],
        foundations={suit: [] for suit in SUITS},
    )


def test_pruned_action_policy_dedupes_and_reports_metadata():
    class DedupeSearchSolitaire(SolitaireGame):
        def search_actions(self, state, player_id, actions):
            return [actions[-1], actions[-1]]

    game = DedupeSearchSolitaire()
    state = _empty_state()
    state.stock = [Card("spades", 9)]
    state.tableau[0] = [TableauCard(Card("clubs", 1), True)]
    legal = game.legal_actions(state)

    selection = select_actions(game, state, mode=ActionPolicyMode.PRUNED)

    assert selection.full_actions == legal
    assert selection.actions == [legal[-1]]
    assert selection.metadata["action_policy_mode"] == ActionPolicyMode.PRUNED
    assert selection.metadata["root_legal_count"] == len(legal)
    assert selection.metadata["root_filtered_count"] == 1
    assert selection.metadata["root_filter_applied"] is True
    assert selection.metadata["root_filter_fallback"] is False


def test_pruned_action_policy_falls_back_when_empty():
    class EmptySearchSolitaire(SolitaireGame):
        def search_actions(self, state, player_id, actions):
            return []

    game = EmptySearchSolitaire()
    state = _empty_state()
    state.stock = [Card("spades", 9)]

    selection = select_actions(game, state, mode=ActionPolicyMode.PRUNED)

    assert selection.actions == game.legal_actions(state)
    assert selection.metadata["root_filter_applied"] is False
    assert selection.metadata["root_filter_fallback"] is True


def test_pruned_action_policy_rejects_illegal_search_action():
    class IllegalSearchSolitaire(SolitaireGame):
        def search_actions(self, state, player_id, actions):
            return [SolitaireAction("RESET_STOCK")]

    game = IllegalSearchSolitaire()
    state = _empty_state()
    state.stock = [Card("spades", 9)]

    with pytest.raises(ValueError, match="search_actions returned illegal"):
        select_actions(game, state, mode=ActionPolicyMode.PRUNED)


def test_initial_deal_is_seeded_and_has_klondike_shape():
    game_a = SolitaireGame(seed=123)
    game_b = SolitaireGame(seed=123)
    game_c = SolitaireGame(seed=124)

    state_a = game_a.initial_state()
    state_b = game_b.initial_state()
    state_c = game_c.initial_state()

    assert state_a.to_tuple() == state_b.to_tuple()
    assert state_a.to_tuple() != state_c.to_tuple()
    assert [len(col) for col in state_a.tableau] == [1, 2, 3, 4, 5, 6, 7]
    assert len(state_a.stock) == 24

    seen = set()
    for col_idx, col in enumerate(state_a.tableau):
        assert [entry.face_up for entry in col] == [False] * col_idx + [True]
        seen.update(entry.card.id for entry in col)
    seen.update(card.id for card in state_a.stock)
    assert len(seen) == 52


def test_draw_stock_moves_three_cards_to_waste_and_undo_restores_state():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("clubs", 1), Card("diamonds", 2), Card("spades", 3)]
    before = state.to_tuple()

    token = game.apply_action(state, SolitaireAction("DRAW_STOCK"))

    assert state.stock == []
    assert [card.label for card in state.waste] == ["3S", "2D", "AC"]
    game.undo_action(state, token)
    assert state.to_tuple() == before


def test_reset_stock_recycles_waste_without_shuffle():
    game = SolitaireGame()
    state = _empty_state()
    state.waste = [Card("clubs", 1), Card("diamonds", 2), Card("spades", 3)]

    action = SolitaireAction("RESET_STOCK")
    assert action in game.legal_actions(state)
    game.apply_action(state, action)

    assert state.waste == []
    assert [card.label for card in state.stock] == ["3S", "2D", "AC"]
    assert state.stock[-1].label == "AC"
    assert state.stock_order_known is True


def test_repeated_position_ends_as_loss_after_threshold():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("clubs", 1)]
    state.record_current_position()

    for _ in range(POSITION_REPEAT_LOSS_THRESHOLD - 1):
        game.apply_action(state, SolitaireAction("DRAW_STOCK"))
        assert not game.is_terminal(state)
        game.apply_action(state, SolitaireAction("RESET_STOCK"))
        assert not game.is_terminal(state)

    game.apply_action(state, SolitaireAction("DRAW_STOCK"))
    assert not game.is_terminal(state)
    game.apply_action(state, SolitaireAction("RESET_STOCK"))
    assert game.is_terminal(state)
    assert state.lost_reason == "repeated_position"
    assert game.rewards(state) == {0: 0.0}


def test_pimc_wrapper_keeps_full_solitaire_root_legal_set():
    game = SolitaireGame(seed=8)
    state = game.initial_state()
    repeated_action = game.legal_actions(state)[0]

    token = game.apply_action(state, repeated_action)
    repeated_key = state.position_key()
    game.undo_action(state, token)
    state.seen_positions[repeated_key] = 1

    wrapped = wrap_if_imperfect(
        _FixedActionAgent(repeated_action),
        game,
        num_worlds=2,
        seed=4,
    )

    assert wrapped.select_action(game, state) == repeated_action


def test_action_heuristic_prefers_hidden_reveal_over_neutral_tableau_shuffle():
    game = SolitaireGame()
    state = _empty_state()
    state.tableau[0] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("spades", 4), True),
    ]
    state.tableau[1] = [TableauCard(Card("hearts", 5), True)]
    state.tableau[2] = [TableauCard(Card("clubs", 8), True)]
    state.tableau[3] = [TableauCard(Card("hearts", 9), True)]
    reveal = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )
    neutral = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=2,
        target_col=3,
        count=1,
    )

    actions = game.legal_actions(state)

    assert reveal in actions
    assert neutral in actions
    assert game.action_heuristic(state, 0, reveal, 0.0) > game.action_heuristic(
        state,
        0,
        neutral,
        0.0,
    )


def test_contextual_action_heuristic_matches_fallback_scoring():
    game = SolitaireGame(seed=8)
    state = game.initial_state()
    actions = game.legal_actions(state)
    context = game.action_heuristic_context(state, 0, actions)

    for action in actions:
        undo = game.apply_action(state, action)
        value_after_action = game.heuristic(state, 0)
        contextual = game.action_heuristic_from_context(
            state,
            0,
            action,
            value_after_action,
            context,
        )
        game.undo_action(state, undo)
        fallback = game.action_heuristic(state, 0, action, value_after_action)

        assert contextual == pytest.approx(fallback)


def test_zero_weight_ordered_tableau_is_not_scanned(monkeypatch):
    from games.solitaire import evaluation

    game = SolitaireGame(seed=8)
    state = game.initial_state()
    weights = dict(evaluation.DEFAULT_WEIGHTS)
    weights["ordered_tableau"] = 0.0

    def fail_ordered_scan(state):
        raise AssertionError("ordered tableau should not be scanned at zero weight")

    monkeypatch.setattr(evaluation, "_ordered_tableau_ratio", fail_ordered_scan)

    evaluation.evaluate(game, state, 0, weights=weights)
    evaluation.evaluate_fast(game, state, 0, weights=weights)


def test_solitaire_heuristic_agent_value_preserves_agent_terminal_semantics():
    from agents.defaults import make_weighted_heuristic
    from games.solitaire.evaluation import DEFAULT_WEIGHTS

    game = SolitaireGame(seed=8)
    state = game.initial_state()
    weighted = make_weighted_heuristic(game, DEFAULT_WEIGHTS)
    action = game.legal_actions(state)[0]

    undo = game.apply_action(state, action)
    try:
        assert not game.is_terminal(state)
        assert game.heuristic_agent_value(state, 0) == pytest.approx(game.heuristic(state, 0))
        assert game.heuristic_agent_value(
            state,
            0,
            weighted._evaluator,
        ) == pytest.approx(weighted._evaluator(game, state, 0))
    finally:
        game.undo_action(state, undo)

    lost = game.initial_state()
    lost.lost_reason = "repeated_position"
    assert game.is_terminal(lost)
    assert game.heuristic(lost, 0) == -1.0
    assert game.heuristic_agent_value(lost, 0) == -1.0


def test_solitaire_heuristic_action_score_matches_applied_scoring_path():
    from agents.defaults import make_weighted_heuristic
    from games.solitaire.evaluation import DEFAULT_WEIGHTS

    game = SolitaireGame(seed=8)
    state = game.initial_state()
    actions = game.legal_actions(state)
    context = game.action_heuristic_context(state, 0, actions)
    weighted = make_weighted_heuristic(game, DEFAULT_WEIGHTS)

    original_tuple = state.to_tuple()
    original_seen = dict(state.seen_positions)
    original_public_seen = dict(state.seen_public_positions)

    for action in actions:
        fast_score = game.heuristic_action_score(state, 0, action, None, context)

        undo = game.apply_action(state, action)
        value_after_action = game.heuristic_agent_value(state, 0)
        contextual_score = game.action_heuristic_from_context(
            state,
            0,
            action,
            value_after_action,
            context,
        )
        game.undo_action(state, undo)

        assert fast_score == pytest.approx(contextual_score)
        assert state.to_tuple() == original_tuple
        assert state.seen_positions == original_seen
        assert state.seen_public_positions == original_public_seen

        weighted_score = game.heuristic_action_score(
            state,
            0,
            action,
            weighted._evaluator,
            context,
        )
        undo = game.apply_action(state, action)
        weighted_value = game.heuristic_agent_value(state, 0, weighted._evaluator)
        weighted_contextual = game.action_heuristic_from_context(
            state,
            0,
            action,
            weighted_value,
            context,
        )
        game.undo_action(state, undo)

        assert weighted_score == pytest.approx(weighted_contextual)


def test_solitaire_heuristic_action_score_matches_repeated_child_penalty():
    game = SolitaireGame(seed=8)
    state = game.initial_state()
    action = game.legal_actions(state)[0]

    undo = game._apply_action_without_recording(state, action)
    child_key = state.position_key()
    child_public_key = state.public_position_key()
    game.undo_action(state, undo)
    state.seen_positions[child_key] = 1
    state.seen_public_positions[child_public_key] = 1

    context = game.action_heuristic_context(state, 0, [action])
    fast_score = game.heuristic_action_score(state, 0, action, None, context)

    undo = game.apply_action(state, action)
    value_after_action = game.heuristic_agent_value(state, 0)
    contextual_score = game.action_heuristic_from_context(
        state,
        0,
        action,
        value_after_action,
        context,
    )
    game.undo_action(state, undo)

    assert fast_score == pytest.approx(contextual_score)
    assert state.seen_positions[child_key] == 1
    assert state.seen_public_positions[child_public_key] == 1


def test_solitaire_position_keys_match_individual_key_methods():
    state = SolitaireGame(seed=8).initial_state()
    state.invalidate_key_caches()

    exact_key, public_key = state.position_keys()

    assert exact_key == state.position_key()
    assert public_key == state.public_position_key()
    assert state._position_key_cache == exact_key
    assert state._public_position_key_cache == public_key


def test_canonical_public_key_reduces_only_tableau_column_symmetry():
    state = _empty_state()
    state.stock = [Card("clubs", 7)]
    state.tableau[0] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("spades", 4), True),
    ]
    state.tableau[1] = [TableauCard(Card("hearts", 5), True)]
    public_key = state.public_position_key()
    canonical_key = state.canonical_public_position_key()

    state.tableau[0], state.tableau[1] = state.tableau[1], state.tableau[0]
    state.invalidate_key_caches()

    assert state.public_position_key() != public_key
    assert state.canonical_public_position_key() == canonical_key

    state.foundations["clubs"].append(Card("clubs", 1))
    state.invalidate_key_caches()
    assert state.canonical_public_position_key() != canonical_key


def test_canonical_public_key_cache_is_restored_by_undo():
    game = SolitaireGame(seed=8)
    state = game.initial_state()
    before = state.canonical_public_position_key()
    action = game.legal_actions(state)[0]

    undo = game.apply_action(state, action)
    assert state.canonical_public_position_key() != before
    game.undo_action(state, undo)

    assert state.canonical_public_position_key() == before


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


def test_solitaire_dominance_removes_column_permutations_and_equivalent_targets():
    game = SolitaireGame()
    state = _empty_state()
    state.tableau[0] = [TableauCard(Card("spades", 13), True)]
    actions = game.legal_actions(state)

    assert len(actions) == NUM_TABLEAU_COLUMNS - 1
    assert solitaire_dominance_actions(state, actions, game=game) == []

    state.tableau[0] = [
        TableauCard(Card("clubs", 2), False),
        TableauCard(Card("spades", 13), True),
    ]
    state.invalidate_key_caches()
    actions = game.legal_actions(state)
    reduced = solitaire_dominance_actions(state, actions, game=game)
    king_moves = [action for action in reduced if action.kind == "TABLEAU_TO_TABLEAU"]

    assert len(actions) == NUM_TABLEAU_COLUMNS - 1
    assert len(king_moves) == 1


def test_solitaire_dominance_removes_repeated_stock_flow():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("clubs", 7)]
    draw = SolitaireAction("DRAW_STOCK")
    undo = game._apply_action_without_recording(state, draw)
    repeated_key = state.public_position_key()
    game.undo_action(state, undo)
    state.seen_public_positions[repeated_key] = 1

    assert game.legal_actions(state) == [draw]
    assert solitaire_dominance_actions(state, [draw], game=game) == []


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


def test_rollout_uses_shared_solitaire_action_priority():
    game = SolitaireGame()
    state = _empty_state()
    state.tableau[0] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("spades", 4), True),
    ]
    state.tableau[1] = [TableauCard(Card("hearts", 5), True)]
    state.tableau[2] = [TableauCard(Card("clubs", 8), True)]
    state.tableau[3] = [TableauCard(Card("hearts", 9), True)]
    reveal = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )
    neutral = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=2,
        target_col=3,
        count=1,
    )

    assert reveal in game.legal_actions(state)
    assert neutral in game.legal_actions(state)
    assert solitaire_action_priority(state, reveal) > solitaire_action_priority(state, neutral)
    best_priority = max(
        solitaire_action_priority(state, action) for action in game.legal_actions(state)
    )
    for seed in range(5):
        action = heuristic_rollout_policy(game, state, random.Random(seed))
        assert solitaire_action_priority(state, action) == best_priority


def test_pruned_solitaire_search_prioritizes_foundation_before_reveal_moves():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("spades", 9)]
    state.tableau[0] = [TableauCard(Card("clubs", 1), True)]
    state.tableau[1] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("spades", 4), True),
    ]
    state.tableau[2] = [TableauCard(Card("hearts", 5), True)]
    foundation = SolitaireAction("TABLEAU_TO_FOUNDATION", source_col=0)
    reveal = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=1,
        target_col=2,
        count=1,
    )

    legal = game.legal_actions(state)
    pruned = select_actions(game, state, mode=ActionPolicyMode.PRUNED).actions

    assert foundation in legal
    assert reveal in legal
    assert foundation in pruned
    assert reveal not in pruned
    assert SolitaireAction("DRAW_STOCK") not in pruned
    assert set(pruned).issubset(set(legal))


def test_pruned_solitaire_search_preserves_reveal_when_no_foundation_move_exists():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("spades", 9)]
    state.tableau[0] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("spades", 4), True),
    ]
    state.tableau[1] = [TableauCard(Card("hearts", 5), True)]
    state.tableau[2] = [TableauCard(Card("clubs", 8), True)]
    state.tableau[3] = [TableauCard(Card("hearts", 9), True)]
    reveal = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )

    legal = game.legal_actions(state)
    pruned = select_actions(game, state, mode=ActionPolicyMode.PRUNED).actions

    assert reveal in legal
    assert reveal in pruned
    assert SolitaireAction("DRAW_STOCK") not in pruned
    assert set(pruned).issubset(set(legal))


def test_pruned_solitaire_search_caps_neutral_tableau_suffixes():
    game = SolitaireGame(rules_variant="legacy_any_rank")
    state = _empty_state()
    state.rules_variant = "legacy_any_rank"
    state.tableau[0] = [
        TableauCard(Card("spades", 13), True),
        TableauCard(Card("hearts", 12), True),
        TableauCard(Card("clubs", 11), True),
        TableauCard(Card("diamonds", 10), True),
        TableauCard(Card("spades", 9), True),
        TableauCard(Card("hearts", 8), True),
        TableauCard(Card("clubs", 7), True),
    ]

    legal = game.legal_actions(state)
    pruned = select_actions(game, state, mode=ActionPolicyMode.PRUNED).actions
    neutral = [
        action
        for action in pruned
        if action.kind == "TABLEAU_TO_TABLEAU"
        and not game._tableau_move_reveals_hidden(state, action)
        and not game._tableau_move_creates_empty_column(state, action)
    ]
    neutral_pairs = {(action.source_col, action.target_col) for action in neutral}

    assert len(legal) > len(pruned)
    assert len(neutral) <= 6
    assert len(neutral_pairs) == len(neutral)
    assert all(action.count == 1 for action in neutral)
    assert set(pruned).issubset(set(legal))


def test_pruned_solitaire_search_gates_foundation_to_tableau_moves():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("spades", 9)]
    state.foundations["clubs"] = [Card("clubs", 1), Card("clubs", 2)]
    state.tableau[0] = [TableauCard(Card("hearts", 3), True)]
    useless = SolitaireAction(
        "FOUNDATION_TO_TABLEAU",
        source_col=SUITS.index("clubs"),
        target_col=0,
    )

    legal = game.legal_actions(state)
    pruned = select_actions(game, state, mode=ActionPolicyMode.PRUNED).actions

    assert useless in legal
    assert useless not in pruned
    assert SolitaireAction("DRAW_STOCK") in pruned


def test_pruned_solitaire_search_keeps_foundation_to_tableau_when_it_unlocks_reveal():
    game = SolitaireGame()
    state = _empty_state()
    state.foundations["spades"] = [
        Card("spades", 1),
        Card("spades", 2),
        Card("spades", 3),
        Card("spades", 4),
    ]
    state.tableau[0] = [TableauCard(Card("hearts", 5), True)]
    state.tableau[1] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("hearts", 3), True),
    ]
    for col_idx in range(2, NUM_TABLEAU_COLUMNS):
        state.tableau[col_idx] = [TableauCard(Card("hearts", 9), True)]
    useful = SolitaireAction(
        "FOUNDATION_TO_TABLEAU",
        source_col=SUITS.index("spades"),
        target_col=0,
    )

    legal = game.legal_actions(state)
    pruned = select_actions(game, state, mode=ActionPolicyMode.PRUNED).actions

    assert useful in legal
    assert useful in pruned
    assert set(pruned).issubset(set(legal))


def test_pruned_solitaire_search_is_non_empty_legal_subset():
    game = SolitaireGame(seed=8)
    state = game.initial_state()
    legal = game.legal_actions(state)

    selection = select_actions(game, state, mode=ActionPolicyMode.PRUNED)

    assert selection.actions
    assert set(selection.actions).issubset(set(legal))
    assert selection.metadata["root_filtered_count"] <= selection.metadata["root_legal_count"]


def test_action_heuristic_rewards_tableau_setup_that_unlocks_foundation():
    game = SolitaireGame()
    state = _empty_state()
    state.foundations["hearts"] = [Card("hearts", 1), Card("hearts", 2)]
    state.tableau[0] = [
        TableauCard(Card("hearts", 3), True),
        TableauCard(Card("clubs", 2), True),
    ]
    state.tableau[1] = [TableauCard(Card("diamonds", 3), True)]
    setup = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )

    actions = game.legal_actions(state)

    assert setup in actions
    assert game.action_heuristic(state, 0, setup, 0.0) > 0.0


def test_foundation_to_tableau_inverse_is_scored_below_stock_flow():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("spades", 9)]
    state.foundations["clubs"] = [Card("clubs", 1), Card("clubs", 2)]
    state.tableau[0] = [TableauCard(Card("hearts", 3), True)]
    draw = SolitaireAction("DRAW_STOCK")
    foundation_to_tableau = SolitaireAction(
        "FOUNDATION_TO_TABLEAU",
        source_col=SUITS.index("clubs"),
        target_col=0,
    )

    actions = game.legal_actions(state)

    assert draw in actions
    assert foundation_to_tableau in actions
    assert game.action_heuristic(state, 0, draw, 0.0) > game.action_heuristic(
        state,
        0,
        foundation_to_tableau,
        0.0,
    )


def test_max_turn_guard_ends_as_loss():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("clubs", 1)]
    state.turn = game.max_game_length - 1

    game.apply_action(state, SolitaireAction("DRAW_STOCK"))

    assert game.is_terminal(state)
    assert state.lost_reason == "max_turns_exceeded"
    assert game.rewards(state) == {0: 0.0}


def test_foundations_start_with_aces_and_build_by_suit():
    game = SolitaireGame()
    state = _empty_state()
    state.waste = [Card("hearts", 1)]

    ace_action = SolitaireAction("WASTE_TO_FOUNDATION")
    assert ace_action in game.legal_actions(state)
    game.apply_action(state, ace_action)
    assert [card.label for card in state.foundations["hearts"]] == ["AH"]

    state.waste = [Card("hearts", 2)]
    assert ace_action in game.legal_actions(state)
    game.apply_action(state, ace_action)
    assert [card.label for card in state.foundations["hearts"]] == ["AH", "2H"]


def test_tableau_requires_descending_alternating_colors():
    game = SolitaireGame()
    state = _empty_state()
    state.tableau[0] = [TableauCard(Card("clubs", 7), True)]
    state.waste = [Card("hearts", 6)]

    red_six = SolitaireAction("WASTE_TO_TABLEAU", target_col=0)
    assert red_six in game.legal_actions(state)

    state.waste = [Card("spades", 6)]
    assert red_six not in game.legal_actions(state)


def test_legacy_empty_tableau_column_accepts_any_visible_card_or_sequence():
    game = SolitaireGame(rules_variant="legacy_any_rank")
    state = _empty_state()
    state.rules_variant = "legacy_any_rank"
    state.waste = [Card("clubs", 12)]

    assert SolitaireAction("WASTE_TO_TABLEAU", target_col=0) in game.legal_actions(state)

    state.waste = []
    state.tableau[1] = [
        TableauCard(Card("hearts", 12), True),
        TableauCard(Card("clubs", 11), True),
    ]
    assert SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=1,
        target_col=0,
        count=2,
    ) in game.legal_actions(state)


def test_tableau_generation_keeps_middle_sequence_starts_for_empty_columns():
    game = SolitaireGame(rules_variant="legacy_any_rank")
    state = _empty_state()
    state.rules_variant = "legacy_any_rank"
    state.tableau[0] = [
        TableauCard(Card("spades", 13), True),
        TableauCard(Card("hearts", 12), True),
        TableauCard(Card("clubs", 11), True),
        TableauCard(Card("diamonds", 10), True),
        TableauCard(Card("spades", 9), True),
        TableauCard(Card("hearts", 8), True),
        TableauCard(Card("clubs", 7), True),
    ]

    actions = set(game.legal_actions(state))

    assert (
        SolitaireAction(
            "TABLEAU_TO_TABLEAU",
            source_col=0,
            target_col=1,
            count=7,
        )
        in actions
    )
    assert (
        SolitaireAction(
            "TABLEAU_TO_TABLEAU",
            source_col=0,
            target_col=1,
            count=4,
        )
        in actions
    )
    assert (
        SolitaireAction(
            "TABLEAU_TO_TABLEAU",
            source_col=0,
            target_col=1,
            count=1,
        )
        in actions
    )


def test_foundation_to_tableau_is_legal_when_tableau_rule_matches():
    game = SolitaireGame()
    state = _empty_state()
    state.foundations["clubs"] = [Card("clubs", 1), Card("clubs", 2)]
    state.tableau[0] = [TableauCard(Card("hearts", 3), True)]
    action = SolitaireAction(
        "FOUNDATION_TO_TABLEAU",
        source_col=SUITS.index("clubs"),
        target_col=0,
    )

    assert action in game.legal_actions(state)
    game.apply_action(state, action)

    assert state.foundations["clubs"] == [Card("clubs", 1)]
    assert state.tableau[0][-1] == TableauCard(Card("clubs", 2), True)


def test_tableau_move_can_reveal_hidden_top_card():
    game = SolitaireGame()
    state = _empty_state()
    state.tableau[0] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("spades", 4), True),
    ]
    state.tableau[1] = [TableauCard(Card("hearts", 5), True)]
    action = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )

    assert action in game.legal_actions(state)
    game.apply_action(state, action)

    assert state.tableau[0][-1].card == Card("diamonds", 9)
    assert state.tableau[0][-1].face_up is True
    assert [entry.card for entry in state.tableau[1]] == [
        Card("hearts", 5),
        Card("spades", 4),
    ]


def test_action_encoding_roundtrips_legal_actions():
    game = SolitaireGame(seed=5)
    state = game.initial_state()

    for action in game.legal_actions(state):
        action_int = game.action_to_int(state, action)
        assert 0 <= action_int < game.num_distinct_actions
        assert game.int_to_action(state, action_int) == action

    mask = game.legal_actions_mask(state)
    assert sum(mask) == len(game.legal_actions(state))


def test_determinization_preserves_public_observation_and_legal_actions():
    game = SolitaireGame(seed=42)
    state = game.initial_state()
    game.apply_action(state, SolitaireAction("DRAW_STOCK"))
    observation = game.observation(state, 0)
    tensor = game.observation_tensor(state, 0)
    legal = set(game.legal_actions(state))

    world = game.sample_determinization(state, 0, random.Random(7))

    assert game.observation(world, 0) == observation
    assert game.observation_tensor(world, 0) == tensor
    assert set(game.legal_actions(world)) == legal
    assert len(world.stock) == len(state.stock)
    assert world.to_tuple() != state.to_tuple()


def test_determinization_preserves_public_repeat_history_for_action_scoring():
    game = SolitaireGame(seed=2)
    state = game.initial_state()
    actions = game.legal_actions(state)
    assert len(actions) > 1
    repeated_action = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=5,
        count=1,
    )
    assert repeated_action in actions

    token = game.apply_action(state, repeated_action)
    repeated_public_key = state.public_position_key()
    game.undo_action(state, token)
    state.seen_public_positions[repeated_public_key] = 1

    world = game.sample_determinization(state, 0, random.Random(7))
    repeated_score = game.action_heuristic(world, 0, repeated_action, 0.0)

    assert world.seen_public_positions[repeated_public_key] == 1
    assert repeated_score < 0.0


def test_solitaire_state_key_includes_repeat_history():
    game = SolitaireGame(seed=2)
    state = game.initial_state()
    clone = state.copy()

    clone.seen_public_positions[clone.public_position_key()] = 4

    assert game.state_key(clone) != game.state_key(state)


def test_solitaire_cached_keys_restore_after_apply_undo():
    game = SolitaireGame(seed=8)
    state = game.initial_state()
    before = game.state_key(state)
    action = game.legal_actions(state)[0]

    token = game.apply_action(state, action)
    assert game.state_key(state) != before

    game.undo_action(state, token)
    assert game.state_key(state) == before


def test_solitaire_no_undo_apply_matches_normal_transition():
    game = SolitaireGame(seed=8)
    state_a = game.initial_state()
    state_b = game.initial_state()
    action = game.legal_actions(state_a)[0]

    game.apply_action(state_a, action)
    game.apply_action_no_undo(state_b, action)

    assert state_b.to_tuple() == state_a.to_tuple()
    assert state_b.seen_positions == state_a.seen_positions
    assert state_b.seen_public_positions == state_a.seen_public_positions


def test_determinization_preserves_known_recycled_stock_order():
    game = SolitaireGame(seed=12)
    state = game.initial_state()
    while state.stock:
        game.apply_action(state, SolitaireAction("DRAW_STOCK"))
    game.apply_action(state, SolitaireAction("RESET_STOCK"))
    stock_labels = [card.label for card in state.stock]
    observation = game.observation(state, 0)
    tensor = game.observation_tensor(state, 0)

    world = game.sample_determinization(state, 0, random.Random(7))

    assert world.stock_order_known is True
    assert [card.label for card in world.stock] == stock_labels
    assert game.observation(world, 0) == observation
    assert game.observation_tensor(world, 0) == tensor


def test_framework_agents_return_legal_solitaire_actions():
    game = SolitaireGame(seed=9)
    state = game.initial_state()

    for key in ("random", "heuristic", "mcts", "alphabeta"):
        raw_agent = create_agent(key, game=game, profile=INTERACTIVE)
        agent = wrap_if_imperfect(raw_agent, game, num_worlds=2, seed=11)
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state)


def test_removed_solitaire_agent_aliases_are_rejected():
    game = SolitaireGame(seed=8)

    for key in ("random_rules", "heuristic_rules", "alphabeta_rules", "mcts_rules"):
        with pytest.raises(KeyError):
            create_agent(key, game=game)


def test_heuristic_rules_penalizes_repeated_stock_cycle_without_policy_pruning():
    game = SolitaireGame()
    state = _empty_state()
    state.waste = [Card("spades", 12)]
    state.tableau[0] = [TableauCard(Card("clubs", 8), True)]
    state.tableau[1] = [TableauCard(Card("hearts", 9), True)]
    state.tableau[2] = [TableauCard(Card("diamonds", 2), True)]
    state.tableau[3] = [TableauCard(Card("clubs", 3), True)]
    state.tableau[4] = [TableauCard(Card("hearts", 4), True)]
    state.tableau[5] = [TableauCard(Card("clubs", 5), True)]
    state.tableau[6] = [TableauCard(Card("diamonds", 6), True)]
    reset = SolitaireAction("RESET_STOCK")
    neutral = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )
    token = game.apply_action(state, reset)
    repeated_reset_key = state.public_position_key()
    game.undo_action(state, token)
    state.seen_public_positions[repeated_reset_key] = 1
    agent = create_agent("heuristic", game=game)

    action = agent.select_action(game, state)
    stats = agent.last_search_stats()

    assert reset in game.legal_actions(state)
    assert neutral in game.legal_actions(state)
    assert action == neutral
    assert stats is not None
    assert stats.extra["root_legal_count"] == len(game.legal_actions(state))
    assert stats.extra["root_filtered_count"] == len(game.legal_actions(state))


def test_alphabeta_rules_scores_full_legal_set_and_penalizes_repeated_stock_cycle():
    game = SolitaireGame()
    state = _empty_state()
    state.waste = [Card("spades", 12)]
    state.tableau[0] = [TableauCard(Card("clubs", 8), True)]
    state.tableau[1] = [TableauCard(Card("hearts", 9), True)]
    state.tableau[2] = [TableauCard(Card("diamonds", 2), True)]
    state.tableau[3] = [TableauCard(Card("clubs", 3), True)]
    state.tableau[4] = [TableauCard(Card("hearts", 4), True)]
    state.tableau[5] = [TableauCard(Card("clubs", 5), True)]
    state.tableau[6] = [TableauCard(Card("diamonds", 6), True)]
    reset = SolitaireAction("RESET_STOCK")
    neutral = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )
    token = game.apply_action(state, reset)
    repeated_reset_key = state.public_position_key()
    game.undo_action(state, token)
    state.seen_public_positions[repeated_reset_key] = 1

    result = alphabeta_root_scores(
        game,
        state,
        depth=2,
        use_transposition_table=True,
        action_policy_mode=ActionPolicyMode.RULES,
    )

    legal = game.legal_actions(state)
    assert reset in legal
    assert neutral in legal
    assert set(result.action_scores) == set(legal)
    assert result.metadata["root_legal_count"] == len(legal)
    assert result.metadata["root_filtered_count"] == len(legal)
    assert result.metadata["algo"] == "single_player"
    assert result.metadata["tt_stores"] > 0
    assert result.action_scores[neutral].value > result.action_scores[reset].value
    assert result.chosen_action != reset


def test_alphabeta_pruned_scores_legal_subset_only():
    game = SolitaireGame(rules_variant="legacy_any_rank")
    state = _empty_state()
    state.rules_variant = "legacy_any_rank"
    state.tableau[0] = [
        TableauCard(Card("spades", 13), True),
        TableauCard(Card("hearts", 12), True),
        TableauCard(Card("clubs", 11), True),
        TableauCard(Card("diamonds", 10), True),
        TableauCard(Card("spades", 9), True),
        TableauCard(Card("hearts", 8), True),
        TableauCard(Card("clubs", 7), True),
    ]
    legal = game.legal_actions(state)

    result = alphabeta_root_scores(
        game,
        state,
        depth=1,
        action_policy_mode=ActionPolicyMode.PRUNED,
    )

    assert result.metadata["action_policy_mode"] == ActionPolicyMode.PRUNED
    assert result.metadata["root_legal_count"] == len(legal)
    assert result.metadata["root_filtered_count"] < len(legal)
    assert set(result.action_scores).issubset(set(legal))
    assert result.chosen_action in legal


def test_mcts_root_selection_uses_visits_and_rewards_not_action_score():
    class NoActionScoreSolitaire(SolitaireGame):
        def action_heuristic(self, state, player_id, action, value_after_action):
            raise AssertionError("plain MCTS root selection must not use action scoring")

    game = NoActionScoreSolitaire()
    state = _empty_state()
    state.waste = [Card("spades", 12)]
    state.tableau[0] = [TableauCard(Card("clubs", 8), True)]
    state.tableau[1] = [TableauCard(Card("hearts", 9), True)]
    reset = SolitaireAction("RESET_STOCK")
    neutral = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )
    root = MCTSNode(parent=None, action=None, player_id=0, untried_actions=[])
    reset_child = MCTSNode(parent=root, action=reset, player_id=0, untried_actions=[])
    neutral_child = MCTSNode(parent=root, action=neutral, player_id=0, untried_actions=[])
    reset_child.visit_count = 3
    neutral_child.visit_count = 3
    reset_child.total_rewards = {0: 1.8}
    neutral_child.total_rewards = {0: 1.5}
    root.children = [reset_child, neutral_child]

    search = MCTSSearch(iterations=1, action_policy_mode=ActionPolicyMode.RULES)

    assert search._best_child_action(game, state, root, 0) == reset


def test_plain_mcts_remains_uct_and_does_not_use_solitaire_policy_priors():
    class NoPriorsSolitaire(SolitaireGame):
        def policy_priors(self, state, player_id, actions):
            raise AssertionError("plain MCTS must not consume policy priors")

    game = NoPriorsSolitaire(seed=8)
    state = game.initial_state()
    search = MCTSSearch(iterations=2, action_policy_mode=ActionPolicyMode.RULES)

    result = search.search_result(game, state)

    assert result.chosen_action in game.legal_actions(state)
    assert result.metadata["selector_mode"] == "mcts"


def test_solitaire_view_adapter_roundtrip_and_hides_hidden_cards():
    game = SolitaireGame(seed=3)
    state = game.initial_state()
    adapter = SolitaireView()

    data = adapter.render_data(game, state, viewer_pid=0)
    json.dumps(data)
    assert data["type"] == "solitaire"
    assert data["stock_size"] == 24
    hidden_entries = [entry for col in data["tableau"] for entry in col if not entry["face_up"]]
    assert hidden_entries
    assert all(entry["card"] is None for entry in hidden_entries)

    payload = adapter.legal_actions_payload(game, state)
    decoded = {adapter.encode_action(state, entry["raw"]) for entry in payload}
    assert decoded == set(game.legal_actions(state))


def test_solitaire_build_session_smoke():
    from interface.game_session import build_session

    session = build_session("solitaire", ["human"], seed=17)
    payload = session.full_state_message()

    json.dumps(payload)
    assert payload["game"] == "solitaire"
    assert payload["num_players"] == 1
    assert payload["render_data"]["stock_size"] == 24


def test_solitaire_ui_uses_rules_alphabeta_and_mcts():
    from agents.determinization import DeterminizationWrapper
    from interface.game_session import build_session

    alphabeta_session = build_session("solitaire", ["alphabeta"], seed=8)
    mcts_session = build_session("solitaire", ["mcts"], seed=8)

    alphabeta_agent = alphabeta_session.agents[0]
    mcts_agent = mcts_session.agents[0]

    assert isinstance(alphabeta_agent, DeterminizationWrapper)
    assert isinstance(mcts_agent, DeterminizationWrapper)
    assert alphabeta_agent.num_worlds == 4
    assert mcts_agent.num_worlds == 4
    assert alphabeta_agent.action_policy_mode == ActionPolicyMode.RULES
    assert alphabeta_agent.inner.action_policy_mode == ActionPolicyMode.RULES
    assert alphabeta_agent.inner.depth == 2
    assert mcts_agent.action_policy_mode == ActionPolicyMode.RULES
    assert mcts_agent.inner.action_policy_mode == ActionPolicyMode.RULES
    assert mcts_agent.inner.search.action_policy_mode == ActionPolicyMode.RULES
    assert mcts_agent.inner.search.rollout_action_policy_mode == ActionPolicyMode.RULES
    assert mcts_agent.inner.search.use_game_rollout_policy is False


def test_solitaire_ga_candidate_matches_ui_heuristic_action_policy():
    from cli.tune_heuristic import _make_weighted_agent
    from games.solitaire.evaluation import DEFAULT_WEIGHTS

    game = SolitaireGame(seed=8)
    ui_heuristic = create_agent("heuristic", game=game, profile=INTERACTIVE)
    ga_candidate = _make_weighted_agent(game, DEFAULT_WEIGHTS)

    assert ui_heuristic.action_policy_mode == ActionPolicyMode.GUARDED
    assert ga_candidate.action_policy_mode == ui_heuristic.action_policy_mode


def test_solitaire_ga_scores_max_turn_abort_below_clean_loss():
    from dataclasses import replace

    from cli.tune_heuristic import FitnessSettings, _match_candidate_score

    settings = FitnessSettings(
        game_name="solitaire",
        num_players=1,
        opponent_name="random",
        games_per_eval=1,
        seed_base=0,
        seat_swap=False,
        pimc_worlds=1,
        draw_score=0.5,
        score_margin_weight=0.0,
        score_margin_scale=10.0,
        win_speed_weight=5.0,
        strict_matches=False,
        max_turns=300,
        solitaire_outcome_scoring=True,
    )
    abort = MatchResult(
        game_name="Solitaire",
        rewards={0: 0.0},
        num_turns=300,
        terminated_cleanly=False,
        abort_reason="max_turns_exceeded",
        state_metrics={
            "foundation_count": 20,
            "face_down_tableau_count": 4,
        },
    )
    clean_loss = MatchResult(
        game_name="Solitaire",
        rewards={0: 0.0},
        num_turns=120,
        terminated_cleanly=True,
        terminal_reason="repeated_position",
        state_metrics={
            "foundation_count": 8,
            "face_down_tableau_count": 6,
        },
    )
    win = MatchResult(
        game_name="Solitaire",
        rewards={0: 1.0},
        num_turns=100,
        terminated_cleanly=True,
        terminal_reason="win",
        state_metrics={"foundation_count": 52, "face_down_tableau_count": 0},
    )

    abort_score = _match_candidate_score(abort, 0, settings)
    loss_score = _match_candidate_score(clean_loss, 0, settings)
    win_score = _match_candidate_score(win, 0, settings)

    assert abort_score < 0.0
    assert 0.0 < loss_score < win_score
    assert win_score == pytest.approx(1.05)
    assert _match_candidate_score(win, 0, replace(settings, win_speed_weight=0)) == 1.0


def test_solitaire_ga_seed_rotation_keeps_generation_batches_deterministic():
    from cli.tune_heuristic import FitnessSettings, _candidate_seed

    settings = FitnessSettings(
        game_name="solitaire",
        num_players=1,
        opponent_name="random",
        games_per_eval=20,
        seed_base=8,
        seat_swap=False,
        pimc_worlds=1,
        draw_score=0.5,
        score_margin_weight=0.0,
        score_margin_scale=10.0,
        win_speed_weight=5.0,
        strict_matches=False,
        max_turns=300,
        generation_index=2,
        seed_batch_stride=20,
    )

    assert [_candidate_seed(settings, i) for i in range(3)] == [80040, 80041, 80042]


def test_run_match_can_suppress_lenient_max_turn_warning(caplog):
    game = SolitaireGame(seed=1)
    agent = create_agent("heuristic", game=game)
    caplog.set_level(logging.WARNING)

    result = run_match(
        game,
        [agent],
        strict=False,
        max_turns=0,
        log_aborts=False,
    )

    assert not result.terminated_cleanly
    assert result.abort_reason == "max_turns_exceeded"
    assert not any("hit max_turns" in record.message for record in caplog.records)


class _FixedActionAgent(Agent):
    def __init__(self, action):
        super().__init__(label="Fixed")
        self.action = action

    def select_action(self, game, state):
        return self.action


def test_local_diagnostic_checkpoint_replays_fixed_work(tmp_path):
    import json

    from experiments.solitaire_diagnostics import diagnose_solitaire, replay_decision

    summary = diagnose_solitaire(
        output_dir=tmp_path, seed=1810, pimc_worlds=2, max_decisions=3, capture_turn=2
    )
    assert summary["status"] == "decision_cutoff"
    assert summary["reward"] is None
    events = [json.loads(line) for line in (tmp_path / "decisions.jsonl").read_text().splitlines()]
    replay = replay_decision(tmp_path / "checkpoint.json")
    expected = next(
        row["action"] for row in events if row["event"] == "finish" and row["turn"] == 2
    )
    assert replay["action"] == expected
    assert replay["state_restored"] and replay["sampled_worlds_match"]
    assert summary["inner_search_count"] > 0
    assert summary["timeout_count"] == 0


def test_canceled_diagnostic_retains_predecision_evidence(monkeypatch, tmp_path):
    import json

    from agents.tree_search_agent import AlphaBetaAgent
    from experiments.solitaire_diagnostics import diagnose_solitaire

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(AlphaBetaAgent, "select_action", interrupt)
    summary = diagnose_solitaire(output_dir=tmp_path, seed=1810, capture_turn=0)
    assert summary["status"] == "interrupted"
    assert summary["reward"] is None
    assert summary["decision_count"] == 0
    assert json.loads((tmp_path / "checkpoint.json").read_text())["turn"] == 0
    events = [json.loads(line) for line in (tmp_path / "decisions.jsonl").read_text().splitlines()]
    assert events[-2]["event"] == "start"
    assert events[-1]["event"] == "unfinished"
    assert summary["unfinished_decision_count"] == 1
    with pytest.raises(FileExistsError):
        diagnose_solitaire(output_dir=tmp_path, seed=1810)


def test_diagnostic_distinguishes_one_slow_call_from_many_calls():
    from experiments.solitaire_diagnostics import summarize_decisions

    def event(sec):
        return {"event": "finish", "elapsed_sec": sec, "inner_searches": []}

    one = summarize_decisions([event(10), event(0.01)], 10.1)
    many = summarize_decisions([event(0.1) for _ in range(100)], 10.1)
    assert one["slowest_decision_fraction"] > 0.99
    assert many["slowest_decision_fraction"] == pytest.approx(0.01)
    assert one["max_ms"] == 10000 and many["max_ms"] == 100
    assert one["overhead_sec"] == pytest.approx(0.09)


def test_solitaire_alpha_injected_deadline_fallback_restores_full_history(monkeypatch):
    import json

    from agents.tree_search_agent import AlphaBetaAgent
    from algorithms.minimax.search import _SearchControl, _SearchTimeout
    from experiments.search_benchmarking import serializable_search_stats
    from experiments.solitaire_diagnostics import state_payload

    game = SolitaireGame(seed=1810)
    state = game.initial_state()
    before = state_payload(state)

    def expire(control):
        control.timed_out = True
        raise _SearchTimeout

    monkeypatch.setattr(_SearchControl, "check_deadline", expire)
    agent = AlphaBetaAgent(depth=2, time_limit_sec=0.01)
    action = agent.select_action(game, state)
    assert action in game.legal_actions(state)
    assert state_payload(state) == before
    stats = serializable_search_stats(agent)
    assert stats["extra"]["timed_out"]
    assert stats["extra"]["completed_depth"] == 0
    json.dumps(stats, allow_nan=False)


@pytest.mark.parametrize("durations", [[5.0, 0.01, 0.01], [0.1, 0.1, 0.1]])
def test_diagnostic_timing_measures_injected_calls(monkeypatch, tmp_path, durations):
    import experiments.solitaire_diagnostics as diag
    from agents.tree_search_agent import AlphaBetaAgent

    now = [0.0]
    remaining = iter(durations)
    monkeypatch.setattr(diag.time, "perf_counter", lambda: now[0])

    def select(agent, game, state):
        now[0] += next(remaining)
        return game.legal_actions(state)[0]

    monkeypatch.setattr(AlphaBetaAgent, "select_action", select)
    result = diag.diagnose_solitaire(output_dir=tmp_path, seed=1810, max_decisions=3)
    assert result["decision_total_sec"] == pytest.approx(sum(durations))
    assert result["max_ms"] == pytest.approx(max(durations) * 1000)
    assert result["overhead_sec"] == 0


@pytest.mark.parametrize("seed", [1810, 20260929, 20261001])
@pytest.mark.parametrize("repeat_count", [0, 1, 2])
def test_single_player_context_matches_fallback_scores_and_restores(seed, repeat_count):
    from algorithms.minimax.search import alphabeta_root_scores
    from experiments.solitaire_diagnostics import state_payload

    class WithoutContext(SolitaireGame):
        def action_heuristic_context(self, state, player_id, actions):
            return None

    game = SolitaireGame(seed=seed)
    state = game.initial_state()
    # Exercise repeat penalties, including a child that reaches the loss threshold.
    for action in game.legal_actions(state):
        undo = game.apply_action(state, action)
        key, public_key = state.position_keys()
        game.undo_action(state, undo)
        if repeat_count:
            state.seen_positions[key] = repeat_count
            state.seen_public_positions[public_key] = repeat_count
    state.invalidate_history_key_cache()
    before = state_payload(state)
    expected = alphabeta_root_scores(WithoutContext(), state, depth=2, use_transposition_table=True)
    actual = alphabeta_root_scores(game, state, depth=2, use_transposition_table=True)
    assert actual.chosen_action == expected.chosen_action
    assert actual.action_scores == expected.action_scores
    assert actual.node_count == expected.node_count
    assert state_payload(state) == before


def test_solitaire_ui_alphabeta_has_budget_and_keeps_hidden_sampling():
    from agents.determinization import DeterminizationWrapper
    from interface.game_session import build_session

    session = build_session("solitaire", ["alphabeta"], seed=1810)
    agent = session.agents[0]
    assert isinstance(agent, DeterminizationWrapper)
    assert agent.num_worlds == 4
    assert agent.inner.time_limit_sec == 0.025
    assert agent.inner.iterative_deepening


def test_determinization_forced_move_does_not_reuse_previous_search_stats():
    from agents.determinization import DeterminizationWrapper
    from agents.tree_search_agent import AlphaBetaAgent

    class ForcedGame(SolitaireGame):
        def legal_actions(self, state):
            return super().legal_actions(state)[:1]

    game = SolitaireGame(seed=1810)
    state = game.initial_state()
    agent = DeterminizationWrapper(AlphaBetaAgent(depth=1), num_worlds=1, seed=1)
    agent.select_action(game, state)
    assert agent.last_search_stats() is not None
    assert agent.select_action(ForcedGame(), state) in game.legal_actions(state)
    assert agent.last_search_stats() is None
