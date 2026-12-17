from __future__ import annotations

from games.solitaire.cards import SUITS, Card
from games.solitaire.game import (
    SolitaireGame,
)
from games.solitaire.state import (
    SolitaireAction,
    TableauCard,
)
from tests.support.solitaire import _empty_state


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
