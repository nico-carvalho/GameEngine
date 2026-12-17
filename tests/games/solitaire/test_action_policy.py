from __future__ import annotations

import random

import pytest

from engine.action_policy import ActionPolicyMode, select_actions
from games.solitaire.cards import SUITS, Card
from games.solitaire.game import (
    SolitaireGame,
    solitaire_action_priority,
    solitaire_dominance_actions,
)
from games.solitaire.rollout import heuristic_rollout_policy
from games.solitaire.state import (
    NUM_TABLEAU_COLUMNS,
    SolitaireAction,
    TableauCard,
)
from tests.support.solitaire import _empty_state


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
