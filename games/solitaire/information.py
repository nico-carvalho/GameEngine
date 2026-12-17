"""Public keys, redaction and consistent sampling of private worlds."""

from __future__ import annotations

import random as _random
from typing import TYPE_CHECKING, Any

from games.solitaire.cards import SUITS, Card, full_deck
from games.solitaire.state import (
    SolitaireState,
    TableauCard,
)

if TYPE_CHECKING:
    from games.solitaire.game import SolitaireGame


def information_state_key(
    game: SolitaireGame,
    state: SolitaireState,
    player_id: int,
) -> Any:
    return (
        tuple(card.id for card in state.stock) if state.stock_order_known else len(state.stock),
        state.stock_order_known,
        game.rules_variant,
        tuple(card.id for card in state.waste),
        tuple((suit, tuple(card.id for card in state.foundations[suit])) for suit in SUITS),
        tuple(
            tuple((entry.card.id if entry.face_up else None, entry.face_up) for entry in col)
            for col in state.tableau
        ),
        state.turn,
        frozenset(state.seen_public_positions.items()),
    )


def determinization_is_unique(game: SolitaireGame, state: SolitaireState, player_id: int) -> bool:
    return state.face_down_tableau_count + (0 if state.stock_order_known else len(state.stock)) <= 1


def sample_determinization(
    game: SolitaireGame,
    state: SolitaireState,
    player_id: int,
    rng: _random.Random | None = None,
) -> SolitaireState:
    rng = rng or _random.Random()
    world = state.copy()
    known_ids = set()
    for card in world.waste:
        known_ids.add(card.id)
    for pile in world.foundations.values():
        for card in pile:
            known_ids.add(card.id)
    for col in world.tableau:
        for entry in col:
            if entry.face_up:
                known_ids.add(entry.card.id)
    if world.stock_order_known:
        for card in world.stock:
            known_ids.add(card.id)

    hidden_slots: list[tuple[str, int]] = []
    for col_idx, col in enumerate(world.tableau):
        for row_idx, entry in enumerate(col):
            if not entry.face_up:
                hidden_slots.append(("tableau", col_idx * 100 + row_idx))
    stock_size = 0 if world.stock_order_known else len(world.stock)

    hidden_cards = [card for card in full_deck() if card.id not in known_ids]
    if len(hidden_cards) != len(hidden_slots) + stock_size:
        raise RuntimeError("Solitaire determinization hidden-card invariant failed")
    rng.shuffle(hidden_cards)

    cursor = 0
    for _, packed_idx in hidden_slots:
        col_idx = packed_idx // 100
        row_idx = packed_idx % 100
        world.tableau[col_idx][row_idx] = TableauCard(hidden_cards[cursor], False)
        cursor += 1
    if not world.stock_order_known:
        world.stock = hidden_cards[cursor:]
    world.restore_sampled_repetition_history()
    return world


def redact(game: SolitaireGame, state: SolitaireState, player_id: int) -> SolitaireState:
    redacted = state.copy()
    placeholder = Card("clubs", 1)
    for col in redacted.tableau:
        for row_idx, entry in enumerate(col):
            if not entry.face_up:
                col[row_idx] = TableauCard(placeholder, False)
    if not redacted.stock_order_known:
        redacted.stock = [placeholder for _ in redacted.stock]
    redacted.seen_positions = {}
    redacted.seen_public_positions = {}
    return redacted
