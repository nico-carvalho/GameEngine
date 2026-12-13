"""Fast, bounded evaluation for international draughts."""

from __future__ import annotations

import math
from collections.abc import Mapping

from engine.game import Game
from games.checkers.state import P0_KING, P0_MAN, P1_KING, CheckersState

DEFAULT_WEIGHTS: dict[str, float] = {
    "man": 1.0,
    "king": 3.0,
    "advancement": 0.12,
    "center": 0.10,
    "mobility": 0.04,
}


def evaluate(
    game: Game, state: CheckersState, player_id: int, weights: Mapping[str, float] | None = None
) -> float:
    if game.is_terminal(state):
        return game.terminal_utility(state, player_id)
    w = weights or DEFAULT_WEIGHTS
    score = 0.0
    for row in range(10):
        for col in range(10):
            piece = state.board[row][col]
            if not piece:
                continue
            owner = 0 if piece in (P0_MAN, P0_KING) else 1
            sign = 1.0 if owner == player_id else -1.0
            king = piece in (P0_KING, P1_KING)
            value = w["king"] if king else w["man"]
            if not king:
                progress = (9 - row if owner == 0 else row) / 9.0
                value += w["advancement"] * progress
            if 2 <= row <= 7 and 2 <= col <= 7:
                value += w["center"]
            score += sign * value
    # Only compute mobility once per evaluation; swapping current is unnecessary.
    mobility = len(game.legal_actions(state))
    score += (1.0 if state.current == player_id else -1.0) * w["mobility"] * mobility
    return max(-1.0, min(1.0, math.tanh(score / 6.0)))
