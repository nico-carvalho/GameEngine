"""State encoders and hand-written action features for 4IR learners."""

from __future__ import annotations

from typing import Any

from games.four_in_a_row.game import FourInARowGame
from games.four_in_a_row.state import EMPTY, FourInARowState

FEATURE_NAMES: tuple[str, ...] = (
    "bias",
    "center_preference",
    "immediate_win",
    "immediate_block",
    "creates_threat",
    "allows_reply_win",
    "line_potential",
)


def canonical_state_key(
    state: FourInARowState,
    *,
    player_id: int | None = None,
) -> tuple[Any, ...]:
    """Return a hashable board key from ``player_id``'s perspective."""

    perspective = state.current if player_id is None else player_id
    my_cell = perspective + 1
    opp_cell = 2 if perspective == 0 else 1
    cells: list[int] = []
    for row in state.grid:
        for cell in row:
            if cell == my_cell:
                cells.append(1)
            elif cell == opp_cell:
                cells.append(-1)
            else:
                cells.append(0)
    winner = 0
    if state.winner is not None:
        winner = 1 if state.winner == perspective else -1
    return (
        state.rows,
        state.cols,
        state.connect,
        1 if state.current == perspective else -1,
        tuple(cells),
        winner,
        bool(state.is_draw),
    )


def absolute_state_key(state: FourInARowState) -> tuple[Any, ...]:
    p0_mask = 0
    p1_mask = 0
    bit = 1
    for row in state.grid:
        for cell in row:
            if cell == 1:
                p0_mask |= bit
            elif cell == 2:
                p1_mask |= bit
            bit <<= 1
    winner = -1 if state.winner is None else state.winner
    return (
        state.rows,
        state.cols,
        state.connect,
        p0_mask,
        p1_mask,
        state.current,
        winner,
        state.is_draw,
    )


def encode_board_planes(
    state: FourInARowState,
    player_id: int | None = None,
) -> list[list[list[float]]]:
    """Return ``[own_disc_plane, opponent_disc_plane]``."""

    perspective = state.current if player_id is None else player_id
    my_cell = perspective + 1
    opp_cell = 2 if perspective == 0 else 1
    mine: list[list[float]] = []
    opp: list[list[float]] = []
    for row in state.grid:
        mine.append([1.0 if cell == my_cell else 0.0 for cell in row])
        opp.append([1.0 if cell == opp_cell else 0.0 for cell in row])
    return [mine, opp]


def flat_board_vector(
    state: FourInARowState,
    player_id: int | None = None,
) -> list[float]:
    planes = encode_board_planes(state, player_id)
    return [value for plane in planes for row in plane for value in row]


def legal_action_mask(game: FourInARowGame, state: FourInARowState) -> list[int]:
    return game.legal_actions_mask(state)


def action_features(
    game: FourInARowGame,
    state: FourInARowState,
    action: int,
    *,
    player_id: int | None = None,
) -> list[float]:
    """Hand-written ``features(state, action)`` for linear Q-learning."""

    legal = game.legal_actions(state)
    if action not in legal:
        raise ValueError(f"Cannot featurize illegal action {action!r}")

    actor = state.current if player_id is None else player_id
    center = (state.cols - 1) / 2.0
    center_preference = 1.0 - (abs(action - center) / max(center, 1.0))
    opponent_threats = _winning_columns_for_player(game, state, 1 - actor)

    undo = game.apply_action(state, action)
    try:
        immediate_win = 1.0 if state.winner == actor else 0.0
        if game.is_terminal(state):
            line_potential = 1.0 if state.winner == actor else 0.0
            creates_threat = 0.0
            allows_reply_win = 0.0
        else:
            creates_threat = 1.0 if _winning_columns_for_player(game, state, actor) else 0.0
            allows_reply_win = (
                1.0 if _winning_columns_for_player(game, state, game.current_player(state)) else 0.0
            )
            line_potential = max(-1.0, min(1.0, game.heuristic(state, actor)))
    finally:
        game.undo_action(state, undo)

    return [
        1.0,
        center_preference,
        immediate_win,
        1.0 if action in opponent_threats else 0.0,
        creates_threat,
        allows_reply_win,
        line_potential,
    ]


def action_feature_dict(
    game: FourInARowGame,
    state: FourInARowState,
    action: int,
    *,
    player_id: int | None = None,
) -> dict[str, float]:
    return dict(
        zip(FEATURE_NAMES, action_features(game, state, action, player_id=player_id), strict=False)
    )


def _winning_columns_for_player(
    game: FourInARowGame,
    state: FourInARowState,
    player_id: int,
) -> set[int]:
    helper = getattr(game, "_winning_columns_for_player", None)
    if callable(helper):
        return set(helper(state, player_id))

    # Fallback for tests or compatible 4IR-like games.
    cell = player_id + 1
    wins: set[int] = set()
    for col in range(state.cols):
        if state.grid[0][col] != EMPTY:
            continue
        row = state.drop_row(col)
        if row < 0:
            continue
        state.grid[row][col] = cell
        try:
            if state._has_win_at(row, col):
                wins.add(col)
        finally:
            state.grid[row][col] = EMPTY
    return wins
