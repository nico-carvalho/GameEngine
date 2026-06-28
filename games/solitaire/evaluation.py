"""Heuristic evaluation for Klondike solitaire."""

from __future__ import annotations

from typing import Any

from games.solitaire.state import NUM_TABLEAU_COLUMNS, SolitaireState

DEFAULT_WEIGHTS: dict[str, float] = {
    "foundation": 0.52,
    "face_up_tableau": 0.20,
    "hidden_tableau": 0.17,
    "mobility": 0.00,
    "empty_columns": 0.04,
    "waste_access": 0.04,
    "ordered_tableau": 0.03,
}
DEFAULT_TURN_PENALTY = 0.001
MAX_TURN_PENALTY = 0.25


def evaluate(
    game: Any,
    state: SolitaireState,
    player_id: int,
    weights: dict[str, float] | None = None,
) -> float:
    """Return a value in [-1, 1] from the sole player's perspective."""

    if state.is_won:
        return 1.0
    if game.is_terminal(state):
        return -1.0

    w = weights or DEFAULT_WEIGHTS
    foundation = state.foundation_count / 52.0
    face_up = state.face_up_tableau_count / 28.0
    hidden = 1.0 - (state.face_down_tableau_count / 21.0)
    mobility_weight = w.get("mobility", 0.0)
    mobility = min(1.0, len(game.legal_actions(state)) / 24.0) if mobility_weight else 0.0
    empty_columns = sum(1 for col in state.tableau if not col) / NUM_TABLEAU_COLUMNS
    waste_access = 0.0 if not state.waste else 0.5
    if state.top_waste() is not None:
        waste_access = 1.0
    ordered = _ordered_tableau_ratio(state)

    score = (
        w.get("foundation", 0.0) * foundation
        + w.get("face_up_tableau", 0.0) * face_up
        + w.get("hidden_tableau", 0.0) * hidden
        + mobility_weight * mobility
        + w.get("empty_columns", 0.0) * empty_columns
        + w.get("waste_access", 0.0) * waste_access
        + w.get("ordered_tableau", 0.0) * ordered
    )
    value = 2.0 * score - 1.0
    value -= _turn_penalty(state, w)
    return _with_repeat_penalty(state, value)


def evaluate_fast(
    game: Any,
    state: SolitaireState,
    player_id: int,
    weights: dict[str, float] | None = None,
) -> float:
    """Cheaper leaf evaluator that avoids generating the full legal list."""

    if state.is_won:
        return 1.0
    if game.is_terminal(state):
        return -1.0
    w = weights or DEFAULT_WEIGHTS
    foundation = state.foundation_count / 52.0
    face_up = state.face_up_tableau_count / 28.0
    hidden = 1.0 - (state.face_down_tableau_count / 21.0)
    empty_columns = sum(1 for col in state.tableau if not col) / NUM_TABLEAU_COLUMNS
    ordered = _ordered_tableau_ratio(state)
    stock_signal = 0.35 if state.stock else 0.0
    waste_signal = 0.25 if state.waste else 0.0
    score = (
        w.get("foundation", 0.0) * foundation
        + w.get("face_up_tableau", 0.0) * face_up
        + w.get("hidden_tableau", 0.0) * hidden
        + w.get("empty_columns", 0.0) * empty_columns
        + w.get("ordered_tableau", 0.0) * ordered
        + 0.10 * stock_signal
        + 0.05 * waste_signal
    )
    value = 2.0 * score - 1.0
    value -= _turn_penalty(state, w)
    return _with_repeat_penalty(state, value)


def _turn_penalty(state: SolitaireState, weights: dict[str, float]) -> float:
    penalty_per_turn = weights.get("turn_penalty", DEFAULT_TURN_PENALTY)
    return min(MAX_TURN_PENALTY, max(0.0, penalty_per_turn) * state.turn)


def _with_repeat_penalty(state: SolitaireState, value: float) -> float:
    repeat_count = state.seen_positions.get(state.position_key(), 0)
    repeat_count = max(
        repeat_count,
        state.seen_public_positions.get(state.public_position_key(), 0),
    )
    penalty = 0.18 * max(0, repeat_count - 1)
    return max(-1.0, min(1.0, value - penalty))


def _ordered_tableau_ratio(state: SolitaireState) -> float:
    total_links = 0
    ordered_links = 0
    for col in state.tableau:
        previous = None
        for entry in col:
            if not entry.face_up:
                continue
            if previous is None:
                previous = entry.card
                continue
            total_links += 1
            if previous.rank == entry.card.rank + 1 and previous.color != entry.card.color:
                ordered_links += 1
            previous = entry.card
    if total_links == 0:
        return 0.0
    return ordered_links / total_links
