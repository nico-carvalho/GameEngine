"""Actor-visible Klondike observations and fixed-size tensors."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from games.solitaire.cards import DECK_SIZE, SUITS
from games.solitaire.state import (
    INITIAL_TABLEAU_HIDDEN_CARDS,
    SolitaireState,
)

if TYPE_CHECKING:
    from games.solitaire.game import SolitaireGame


def observation(game: SolitaireGame, state: SolitaireState, player_id: int) -> dict[str, Any]:
    return {
        "current_player": 0,
        "turn": state.turn,
        "stock_size": len(state.stock),
        "stock_order_known": state.stock_order_known,
        "stock": ([card.to_payload() for card in state.stock] if state.stock_order_known else None),
        "lost_reason": state.lost_reason,
        "waste": [card.to_payload() for card in state.waste],
        "foundations": {
            suit: [card.to_payload() for card in state.foundations[suit]] for suit in SUITS
        },
        "tableau": [
            [
                {
                    "face_up": entry.face_up,
                    "card": entry.card.to_payload() if entry.face_up else None,
                }
                for entry in col
            ]
            for col in state.tableau
        ],
    }


def observation_tensor(
    game: SolitaireGame,
    state: SolitaireState,
    player_id: int,
) -> list[float]:
    t: list[float] = []
    t.append(len(state.stock) / 24.0)
    t.append(1.0 if state.stock_order_known else 0.0)
    t.append(len(state.waste) / 24.0)
    t.append(state.foundation_count / DECK_SIZE)
    t.append(state.face_up_tableau_count / 28.0)
    t.append(state.face_down_tableau_count / INITIAL_TABLEAU_HIDDEN_CARDS)
    t.append(min(1.0, state.turn / max(1, game.max_game_length)))
    public_repeats = state.seen_public_positions.get(
        state.public_position_key(),
        0,
    )
    t.append(min(1.0, public_repeats / 10.0))
    t.append(1.0 if state.is_lost else 0.0)
    for slot in range(24):
        card_id = state.waste[slot].id if slot < len(state.waste) else None
        _append_card_one_hot(t, card_id)
    for slot in range(24):
        card_id = (
            state.stock[slot].id if state.stock_order_known and slot < len(state.stock) else None
        )
        _append_card_one_hot(t, card_id)
    for suit in SUITS:
        t.append(len(state.foundations[suit]) / 13.0)
    for col in state.tableau:
        for row in range(DECK_SIZE):
            entry = col[row] if row < len(col) else None
            if entry is None:
                t.extend((1.0, 0.0, 0.0))
                _append_card_one_hot(t, None)
            elif not entry.face_up:
                t.extend((0.0, 1.0, 0.0))
                _append_card_one_hot(t, None)
            else:
                t.extend((0.0, 0.0, 1.0))
                _append_card_one_hot(t, entry.card.id)
    return t


def _append_card_one_hot(values: list[float], card_id: int | None) -> None:
    for candidate_id in range(DECK_SIZE):
        values.append(1.0 if card_id == candidate_id else 0.0)
