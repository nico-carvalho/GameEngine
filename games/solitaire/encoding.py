"""Stable action slots and legal decoding. The engine builds masks from these slots."""

from __future__ import annotations

from typing import TYPE_CHECKING

from games.solitaire.cards import SUITS
from games.solitaire.state import (
    NUM_TABLEAU_COLUMNS,
    SolitaireAction,
    SolitaireState,
)

if TYPE_CHECKING:
    from games.solitaire.game import SolitaireGame

_DRAW_SLOT = 0
_RESET_STOCK_SLOT = 1
_WASTE_TO_FOUNDATION_BASE = 2
_TABLEAU_TO_FOUNDATION_BASE = _WASTE_TO_FOUNDATION_BASE + len(SUITS)
_WASTE_TO_TABLEAU_BASE = _TABLEAU_TO_FOUNDATION_BASE + NUM_TABLEAU_COLUMNS
_FOUNDATION_TO_TABLEAU_BASE = _WASTE_TO_TABLEAU_BASE + NUM_TABLEAU_COLUMNS
_FOUNDATION_TO_TABLEAU_SLOTS = len(SUITS) * NUM_TABLEAU_COLUMNS
_TABLEAU_TO_TABLEAU_BASE = _FOUNDATION_TO_TABLEAU_BASE + _FOUNDATION_TO_TABLEAU_SLOTS
_MAX_MOVE_COUNT = 13
_TABLEAU_TO_TABLEAU_SLOTS = NUM_TABLEAU_COLUMNS * NUM_TABLEAU_COLUMNS * _MAX_MOVE_COUNT
_NUM_ACTIONS = _TABLEAU_TO_TABLEAU_BASE + _TABLEAU_TO_TABLEAU_SLOTS


def action_to_int(game: SolitaireGame, state: SolitaireState, action: SolitaireAction) -> int:
    if action.kind == "DRAW_STOCK":
        return _DRAW_SLOT
    if action.kind == "RESET_STOCK":
        return _RESET_STOCK_SLOT
    if action.kind == "WASTE_TO_FOUNDATION":
        card = state.top_waste()
        suit_idx = SUITS.index(card.suit) if card is not None else 0
        return _WASTE_TO_FOUNDATION_BASE + suit_idx
    if action.kind == "TABLEAU_TO_FOUNDATION":
        return _TABLEAU_TO_FOUNDATION_BASE + action.source_col
    if action.kind == "WASTE_TO_TABLEAU":
        return _WASTE_TO_TABLEAU_BASE + action.target_col
    if action.kind == "FOUNDATION_TO_TABLEAU":
        return (
            _FOUNDATION_TO_TABLEAU_BASE
            + action.source_col * NUM_TABLEAU_COLUMNS
            + action.target_col
        )
    if action.kind == "TABLEAU_TO_TABLEAU":
        return (
            _TABLEAU_TO_TABLEAU_BASE
            + ((action.source_col * NUM_TABLEAU_COLUMNS + action.target_col) * _MAX_MOVE_COUNT)
            + (action.count - 1)
        )
    raise ValueError(f"Cannot encode solitaire action: {action!r}")


def int_to_action(
    game: SolitaireGame,
    state: SolitaireState,
    action_int: int,
) -> SolitaireAction | None:
    if not 0 <= action_int < game.num_distinct_actions:
        return None
    for action in game.legal_actions(state):
        if game.action_to_int(state, action) == action_int:
            return action
    return None
