"""Cheap tactical rollout policy for draughts MCTS."""

from __future__ import annotations

import random

from engine.game import Game
from games.checkers.state import CheckersAction, CheckersState


def heuristic_rollout_policy(
    game: Game[CheckersState, CheckersAction], state: CheckersState, rng: random.Random
) -> CheckersAction | None:
    actions = game.legal_actions_rollout(state)
    if not actions:
        return None
    captures = [action for action in actions if action.captures]
    if captures:

        def capture_score(action: CheckersAction) -> tuple[int, int, int]:
            captured_value = sum(
                3 if state.board[row][col] >= 3 else 1 for row, col in action.captures
            )
            end_row, end_col = action.path[-1]
            promotes = int(end_row == (0 if state.current == 0 else 9))
            return (captured_value, promotes, -abs(2 * end_col - 9))

        ordered = sorted(captures, key=capture_score, reverse=True)
        return ordered[0] if rng.random() < 0.9 else rng.choice(ordered)

    # Develop toward promotion and the broad centre while retaining enough
    # diversity for MCTS not to become a deterministic one-line search.
    if rng.random() < 0.88:

        def quiet_score(action: CheckersAction) -> tuple[int, int, int, int]:
            start_row, _ = action.path[0]
            end_row, end_col = action.path[-1]
            progress = start_row - end_row if state.current == 0 else end_row - start_row
            promotes = int(end_row == (0 if state.current == 0 else 9))
            centre = 5 - abs(2 * end_col - 9)
            edge = int(end_col in (0, 9))
            return (promotes, progress, centre, edge)

        return max(actions, key=quiet_score)
    return rng.choice(actions)
