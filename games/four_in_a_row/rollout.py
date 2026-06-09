"""Heuristic rollout policy for 4 in a Row.

Rollouts keep the classic MCTS tree policy unchanged; this policy only
chooses legal simulation moves after expansion. The rules are intentionally
one-ply tactical and cheap: take wins, block a single direct loss, avoid
giving the opponent an immediate win, then prefer center columns.
"""

from __future__ import annotations

import random
from typing import Any

from engine.game import Game
from games.four_in_a_row.state import EMPTY, FourInARowState


def _winning_columns(state: FourInARowState, player_id: int, actions: list[int]) -> set[int]:
    cell = player_id + 1
    wins: set[int] = set()
    for col in actions:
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


def _opponent_reply_wins(state: FourInARowState, action: int) -> set[int]:
    moving_player = state.current
    undo = state.apply_move(action)
    try:
        if state.is_over:
            return set()
        return _winning_columns(state, 1 - moving_player, state.legal_moves())
    finally:
        state.undo_move(undo)


def heuristic_rollout_policy(
    game: Game,
    state: FourInARowState,
    rng: random.Random,
) -> Any:
    actions = game.legal_actions_rollout(state)
    if not actions:
        return None

    current = state.current
    center = (state.cols - 1) / 2.0

    my_wins = _winning_columns(state, current, actions)
    if my_wins:
        return min(my_wins, key=lambda col: abs(col - center))

    opponent_wins = _winning_columns(state, 1 - current, actions)
    if len(opponent_wins) == 1:
        return next(iter(opponent_wins))

    safe_actions = [
        action for action in actions
        if not _opponent_reply_wins(state, action)
    ]
    candidates = safe_actions or actions

    if len(candidates) > 1 and rng.random() < 0.08:
        return rng.choice(candidates)

    return min(
        candidates,
        key=lambda col: (abs(col - center), rng.random()),
    )
