"""Heuristic evaluation for Klondike solitaire."""

from __future__ import annotations

from typing import Any

from games.solitaire.state import NUM_TABLEAU_COLUMNS, SolitaireState

DEFAULT_WEIGHTS: dict[str, float] = {
    "foundation": 0.52,
    "face_up_tableau": 0.30,
    "hidden_tableau": 0.19,
    "mobility": 0.00,
    "empty_columns": 0.02,
    "waste_access": 0.04,
    "ordered_tableau": 0.00,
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
    return evaluate_non_terminal(game, state, player_id, weights=weights)


def evaluate_non_terminal(
    game: Any,
    state: SolitaireState,
    player_id: int,
    weights: dict[str, float] | None = None,
    *,
    apply_repeat_penalty: bool = True,
) -> float:
    """Evaluate a known non-terminal state."""

    w = weights or DEFAULT_WEIGHTS
    foundation = state.foundation_count / 52.0
    face_up_count, face_down_count = _tableau_visibility_counts(state)
    face_up = face_up_count / 28.0
    hidden = 1.0 - (face_down_count / 21.0)
    mobility_weight = w.get("mobility", 0.0)
    mobility = min(1.0, len(game.legal_actions(state)) / 24.0) if mobility_weight else 0.0
    empty_weight = w.get("empty_columns", 0.0)
    empty_columns = (
        sum(1 for col in state.tableau if not col) / NUM_TABLEAU_COLUMNS
        if empty_weight
        else 0.0
    )
    waste_weight = w.get("waste_access", 0.0)
    waste_access = 0.0
    if waste_weight:
        waste_access = 0.0 if not state.waste else 0.5
        if state.top_waste() is not None:
            waste_access = 1.0
    ordered_weight = w.get("ordered_tableau", 0.0)
    ordered = _ordered_tableau_ratio(state) if ordered_weight else 0.0

    score = (
        w.get("foundation", 0.0) * foundation
        + w.get("face_up_tableau", 0.0) * face_up
        + w.get("hidden_tableau", 0.0) * hidden
        + mobility_weight * mobility
        + empty_weight * empty_columns
        + waste_weight * waste_access
        + ordered_weight * ordered
    )
    value = 2.0 * score - 1.0
    value -= _turn_penalty(state, w)
    if apply_repeat_penalty:
        return _with_repeat_penalty(state, value)
    return value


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
    face_up_count, face_down_count = _tableau_visibility_counts(state)
    face_up = face_up_count / 28.0
    hidden = 1.0 - (face_down_count / 21.0)
    empty_weight = w.get("empty_columns", 0.0)
    empty_columns = (
        sum(1 for col in state.tableau if not col) / NUM_TABLEAU_COLUMNS
        if empty_weight
        else 0.0
    )
    ordered_weight = w.get("ordered_tableau", 0.0)
    ordered = _ordered_tableau_ratio(state) if ordered_weight else 0.0
    stock_signal = 0.35 if state.stock else 0.0
    waste_signal = 0.25 if state.waste else 0.0
    score = (
        w.get("foundation", 0.0) * foundation
        + w.get("face_up_tableau", 0.0) * face_up
        + w.get("hidden_tableau", 0.0) * hidden
        + empty_weight * empty_columns
        + ordered_weight * ordered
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
    key, public_key = state.position_keys()
    repeat_count = state.seen_positions.get(key, 0)
    public_repeat_count = state.seen_public_positions.get(public_key, 0)
    penalty = repeat_penalty_for_counts(repeat_count, public_repeat_count)
    return max(-1.0, min(1.0, value - penalty))


def repeat_penalty_for_counts(exact_count: int, public_count: int) -> float:
    return 0.18 * max(
        0,
        max(exact_count, public_count) - 1,
    )


def _tableau_visibility_counts(state: SolitaireState) -> tuple[int, int]:
    face_up = 0
    face_down = 0
    for col in state.tableau:
        for entry in col:
            if entry.face_up:
                face_up += 1
            else:
                face_down += 1
    return face_up, face_down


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
