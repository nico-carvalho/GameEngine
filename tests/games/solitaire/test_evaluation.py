from __future__ import annotations

import pytest

from games.solitaire.cards import SUITS, Card
from games.solitaire.game import (
    SolitaireGame,
)
from games.solitaire.state import (
    SolitaireAction,
    TableauCard,
)
from tests.support.solitaire import _empty_state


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
