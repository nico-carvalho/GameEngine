from __future__ import annotations

from games.solitaire.cards import Card
from games.solitaire.game import (
    SolitaireGame,
)
from games.solitaire.state import (
    POSITION_REPEAT_LOSS_THRESHOLD,
    SolitaireAction,
)
from tests.support.solitaire import _empty_state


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
