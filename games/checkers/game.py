"""International draughts implementation for the generic game contract."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from algorithms.constants import ALPHABETA_DEPTH_BY_GAME, heuristic_to_reward
from engine.game import Game, GameType
from games.checkers.evaluation import evaluate
from games.checkers.state import (
    EMPTY,
    P0_KING,
    P0_MAN,
    P1_KING,
    P1_MAN,
    CheckersAction,
    CheckersState,
    PositionKey,
    Square,
)

DIAGONALS = ((-1, -1), (-1, 1), (1, -1), (1, 1))


@dataclass(slots=True)
class UndoToken:
    action: CheckersAction
    moved_piece: int
    captured_pieces: tuple[int, ...]
    previous_current: int
    previous_ply: int
    previous_non_progress: int
    previous_version: int
    previous_repetition_count: int
    added_key: PositionKey
    previous_cache_key: Any
    previous_cache: Any
    previous_endgame_deadline: int | None


def _owner(piece: int) -> int:
    return 0 if piece in (P0_MAN, P0_KING) else 1


class CheckersGame(Game[CheckersState, CheckersAction]):
    """10x10 international draughts with maximum-capture priority."""

    BOARD_SIZE = 10
    DRAW_NON_PROGRESS_PLIES = 50
    # Every (dark-square origin, dark-square destination) pair has a stable slot.
    ACTION_SLOTS = 50 * 50

    rules_version = 3
    observation_version = 2
    action_codec_version = 2

    def __init__(self, seed: int | None = None) -> None:
        self._seed = seed

    @property
    def name(self) -> str:
        return "Checkers"

    @property
    def num_players(self) -> int:
        return 2

    @property
    def game_type(self) -> GameType:
        return (
            GameType.SEQUENTIAL
            | GameType.PERFECT_INFORMATION
            | GameType.DETERMINISTIC
            | GameType.ZERO_SUM
        )

    @property
    def max_game_length(self) -> int:
        return 400

    @property
    def num_distinct_actions(self) -> int:
        return self.ACTION_SLOTS

    def recommended_alphabeta_depth(self) -> int:
        return ALPHABETA_DEPTH_BY_GAME["checkers"]

    def recommended_mcts_truncation(self) -> int:
        return 24

    def recommended_progressive_widening(self) -> bool:
        """Order low-budget expansion and bound flying-king branching."""
        return True

    def initial_state(self) -> CheckersState:
        return CheckersState.new_game()

    def clone_state(self, state: CheckersState) -> CheckersState:
        return state.copy()

    def current_player(self, state: CheckersState) -> int:
        return state.current

    def legal_actions(self, state: CheckersState) -> list[CheckersAction]:
        if self._draw_by_rule(state):
            return []
        cache_key = state.version
        if state._legal_cache_key == cache_key and state._legal_cache is not None:
            return list(state._legal_cache)
        captures: list[CheckersAction] = []
        quiet: list[CheckersAction] = []
        for row in range(10):
            for col in range(10):
                piece = state.board[row][col]
                if piece == EMPTY or (1 - (piece & 1)) != state.current:
                    continue
                piece_captures = self._captures_from(state.board, (row, col), piece)
                if piece_captures:
                    captures.extend(piece_captures)
                elif not captures:
                    quiet.extend(self._quiet_from(state.board, (row, col), piece))
        if captures:
            maximum = max(len(action.captures) for action in captures)
            result = list(
                {
                    (action.path[0], action.path[-1], frozenset(action.captures)): action
                    for action in reversed(captures)
                    if len(action.captures) == maximum
                }.values()
            )
            result.reverse()
        else:
            result = quiet
        state._legal_cache_key = cache_key
        state._legal_cache = tuple(result)
        return result

    def legal_actions_rollout(self, state: CheckersState) -> list[CheckersAction]:
        return self.legal_actions(state)

    def _quiet_from(
        self, board: list[list[int]], start: Square, piece: int
    ) -> list[CheckersAction]:
        row, col = start
        actions: list[CheckersAction] = []
        if piece in (P0_KING, P1_KING):
            for dr, dc in DIAGONALS:
                r, c = row + dr, col + dc
                while 0 <= r < 10 and 0 <= c < 10 and board[r][c] == EMPTY:
                    actions.append(CheckersAction((start, (r, c))))
                    r, c = r + dr, c + dc
        else:
            dr = -1 if piece == P0_MAN else 1
            for dc in (-1, 1):
                r, c = row + dr, col + dc
                if 0 <= r < 10 and 0 <= c < 10 and board[r][c] == EMPTY:
                    actions.append(CheckersAction((start, (r, c))))
        return actions

    def _captures_from(
        self, board: list[list[int]], start: Square, piece: int
    ) -> list[CheckersAction]:
        results: list[CheckersAction] = []

        def visit(position: Square, path: tuple[Square, ...], taken: tuple[Square, ...]) -> None:
            found = False
            row, col = position
            piece_owner = 1 - (piece & 1)
            if piece in (P0_KING, P1_KING):
                for dr, dc in DIAGONALS:
                    r, c = row + dr, col + dc
                    while 0 <= r < 10 and 0 <= c < 10 and board[r][c] == EMPTY:
                        r, c = r + dr, c + dc
                    if (
                        not (0 <= r < 10 and 0 <= c < 10)
                        or board[r][c] == EMPTY
                        or (r, c) in taken
                        or (1 - (board[r][c] & 1)) == piece_owner
                    ):
                        continue
                    captured = (r, c)
                    lr, lc = r + dr, c + dc
                    while 0 <= lr < 10 and 0 <= lc < 10 and board[lr][lc] == EMPTY:
                        found = True
                        board[row][col] = EMPTY
                        board[lr][lc] = piece
                        visit((lr, lc), path + ((lr, lc),), taken + (captured,))
                        board[lr][lc] = EMPTY
                        board[row][col] = piece
                        lr, lc = lr + dr, lc + dc
            else:
                for dr, dc in DIAGONALS:
                    r, c, lr, lc = row + dr, col + dc, row + 2 * dr, col + 2 * dc
                    if (
                        not (0 <= lr < 10 and 0 <= lc < 10)
                        or board[lr][lc] != EMPTY
                        or board[r][c] == EMPTY
                        or (r, c) in taken
                        or (1 - (board[r][c] & 1)) == piece_owner
                    ):
                        continue
                    found = True
                    board[row][col] = EMPTY
                    board[lr][lc] = piece
                    visit((lr, lc), path + ((lr, lc),), taken + ((r, c),))
                    board[lr][lc] = EMPTY
                    board[row][col] = piece
            if taken and not found:
                results.append(CheckersAction(path, taken))

        visit(start, (start,), ())
        return results

    def apply_action(self, state: CheckersState, action: CheckersAction) -> UndoToken:
        if action not in self.legal_actions(state):
            raise ValueError(f"Illegal checkers action: {action}")
        start, end = action.path[0], action.path[-1]
        piece = state.board[start[0]][start[1]]
        captured_pieces = tuple(state.board[r][c] for r, c in action.captures)
        previous = (
            state.current,
            state.ply_count,
            state.non_progress_plies,
            state.version,
            state.current_repetition_count,
        )
        previous_cache = (state._legal_cache_key, state._legal_cache)
        previous_deadline = state.endgame_deadline
        state.board[start[0]][start[1]] = EMPTY
        for r, c in action.captures:
            state.board[r][c] = EMPTY
        promoted = (piece == P0_MAN and end[0] == 0) or (piece == P1_MAN and end[0] == 9)
        placed = (
            P0_KING
            if piece == P0_MAN and promoted
            else P1_KING
            if piece == P1_MAN and promoted
            else piece
        )
        state.board[end[0]][end[1]] = placed
        state.current = 1 - state.current
        state.ply_count += 1
        state.version += 1
        state.non_progress_plies = (
            0 if action.captures or piece in (P0_MAN, P1_MAN) else state.non_progress_plies + 1
        )
        state.update_endgame_deadline()
        key = state.position_key()
        state.repetition[key] = state.repetition.get(key, 0) + 1
        state.current_repetition_count = state.repetition[key]
        state._legal_cache_key = None
        state._legal_cache = None
        return UndoToken(
            action, piece, captured_pieces, *previous, key, *previous_cache, previous_deadline
        )

    def apply_action_no_undo(self, state: CheckersState, action: CheckersAction) -> None:
        self.apply_action(state, action)

    def undo_action(self, state: CheckersState, token: UndoToken) -> None:
        count = state.repetition[token.added_key]
        if count == 1:
            del state.repetition[token.added_key]
        else:
            state.repetition[token.added_key] = count - 1
        start, end = token.action.path[0], token.action.path[-1]
        state.board[end[0]][end[1]] = EMPTY
        state.board[start[0]][start[1]] = token.moved_piece
        for square, piece in zip(token.action.captures, token.captured_pieces, strict=False):
            state.board[square[0]][square[1]] = piece
        state.current = token.previous_current
        state.ply_count = token.previous_ply
        state.non_progress_plies = token.previous_non_progress
        state.version = token.previous_version
        state.current_repetition_count = token.previous_repetition_count
        state._legal_cache_key = token.previous_cache_key
        state._legal_cache = token.previous_cache
        state.endgame_deadline = token.previous_endgame_deadline

    def _draw_by_rule(self, state: CheckersState) -> bool:
        if state.endgame_deadline is not None and state.ply_count >= state.endgame_deadline:
            # A loss on the last allowed move takes precedence over the draw.
            return any(
                self._quiet_from(state.board, (r, c), piece)
                or self._captures_from(state.board, (r, c), piece)
                for r, row in enumerate(state.board)
                for c, piece in enumerate(row)
                if piece and _owner(piece) == state.current
            )
        return (
            state.non_progress_plies >= self.DRAW_NON_PROGRESS_PLIES
            or state.current_repetition_count >= 3
        )

    def is_terminal(self, state: CheckersState) -> bool:
        if self._draw_by_rule(state):
            return True
        return not any(
            piece and (1 - (piece & 1)) == state.current for row in state.board for piece in row
        ) or not self.legal_actions(state)

    def rewards(self, state: CheckersState) -> dict[int, float]:
        if not self.is_terminal(state):
            return {0: 0.0, 1: 0.0}
        if self._draw_by_rule(state):
            return {0: 0.5, 1: 0.5}
        loser = state.current
        return {loser: 0.0, 1 - loser: 1.0}

    def heuristic(self, state: CheckersState, player_id: int) -> float:
        return evaluate(self, state, player_id)

    def heuristic_fast(self, state: CheckersState, player_id: int) -> float:
        """Fast material value with a one-ply capture quiescence extension."""
        actions = self.legal_actions(state)
        if actions and actions[0].captures:
            actor = state.current
            best_actor_value = -2.0
            for action in actions:
                undo = self.apply_action(state, action)
                try:
                    actor_value = self._static_heuristic(state, actor)
                    if actor_value > best_actor_value:
                        best_actor_value = actor_value
                finally:
                    self.undo_action(state, undo)
            return best_actor_value if player_id == actor else -best_actor_value
        return self._static_heuristic(state, player_id)

    @staticmethod
    def _static_heuristic(state: CheckersState, player_id: int) -> float:
        score = 0.0
        for row_index, row in enumerate(state.board):
            for piece in row:
                if not piece:
                    continue
                owner = 1 - (piece & 1)
                value = 3.0 if piece in (P0_KING, P1_KING) else 1.0
                if piece in (P0_MAN, P1_MAN):
                    value += 0.12 * ((9 - row_index if owner == 0 else row_index) / 9.0)
                score += value if owner == player_id else -value
        # Rational saturation, cheaper than tanh and monotonic in material.
        return max(-1.0, min(1.0, score / (6.0 + abs(score))))

    def heuristic_action_score(
        self,
        state: CheckersState,
        player_id: int,
        action: CheckersAction,
        evaluator: Callable[..., float] | None,
        action_context: Any,
    ) -> float:
        """One-opponent-reply tactical score for the greedy heuristic agent."""
        del action_context
        undo = self.apply_action(state, action)
        try:
            if self.is_terminal(state):
                return self.terminal_utility(state, player_id)
            replies = self.legal_actions(state)
            worst = 1.0
            for reply in replies:
                reply_undo = self.apply_action(state, reply)
                try:
                    if self.is_terminal(state):
                        value = self.terminal_utility(state, player_id)
                    else:
                        continuations = self.legal_actions(state)
                        value = -2.0
                        for continuation in continuations:
                            continuation_undo = self.apply_action(state, continuation)
                            try:
                                if self.is_terminal(state):
                                    continuation_value = self.terminal_utility(state, player_id)
                                elif evaluator is not None:
                                    continuation_value = evaluator(self, state, player_id)
                                else:
                                    continuation_value = self.heuristic_fast(state, player_id)
                                value = max(value, continuation_value)
                            finally:
                                self.undo_action(state, continuation_undo)
                    worst = min(worst, value)
                finally:
                    self.undo_action(state, reply_undo)
            return worst
        finally:
            self.undo_action(state, undo)

    def search_leaf_rewards(self, state: CheckersState) -> dict[int, float]:
        if self.is_terminal(state):
            return self.rewards(state)
        h = self.heuristic_fast(state, 0)
        return {0: heuristic_to_reward(h), 1: heuristic_to_reward(-h)}

    def default_rollout_policy(
        self,
    ) -> Callable[[Game, CheckersState, random.Random], CheckersAction | None]:
        from games.checkers.rollout import heuristic_rollout_policy

        return heuristic_rollout_policy

    @staticmethod
    def move_ordering(
        game: Game, state: CheckersState, actions: list[CheckersAction]
    ) -> list[CheckersAction]:
        def score(action: CheckersAction) -> tuple[int, int, int]:
            end_row, end_col = action.path[-1]
            piece = state.board[action.path[0][0]][action.path[0][1]]
            promotes = int((piece == P0_MAN and end_row == 0) or (piece == P1_MAN and end_row == 9))
            center = 5 - abs(2 * end_col - 9)
            return (len(action.captures), promotes, center)

        return sorted(actions, key=score, reverse=True)

    def policy_priors(
        self, state: CheckersState, player_id: int, actions: list[CheckersAction]
    ) -> dict[CheckersAction, float]:
        if not actions:
            return {}
        values = {
            a: 1.0 + 3.0 * len(a.captures) + (1.0 if a.path[-1][0] in (0, 9) else 0.0)
            for a in actions
        }
        total = sum(values.values())
        return {a: v / total for a, v in values.items()}

    @staticmethod
    def _square_index(square: Square) -> int:
        row, col = square
        return row * 5 + col // 2

    def action_encoder(self, state: CheckersState) -> Callable[[CheckersAction], int]:
        return self._action_codes(state).__getitem__

    def action_to_int(self, state: CheckersState, action: CheckersAction) -> int:
        return self._action_codes(state)[action]

    def _action_codes(self, state: CheckersState) -> dict[CheckersAction, int]:
        """Keep endpoint slots where unique; use vacant slots for distinct routes.

        Codes are state-conditioned, as the Game API permits. The full move is
        always serialized in events; a code alone is not a portable move record.
        """
        codes: dict[CheckersAction, int] = {}
        used: set[int] = set()
        collisions = []
        for action in self.legal_actions(state):
            code = self._square_index(action.path[0]) * 50 + self._square_index(action.path[-1])
            if code in used:
                collisions.append(action)
            else:
                codes[action] = code
                used.add(code)
        free = (i for i in range(self.ACTION_SLOTS) if i not in used)
        for action in collisions:
            allocated = next(free, None)
            if allocated is None:
                raise ValueError("Checkers legal moves exceed the declared action space")
            codes[action] = allocated
        return codes

    def int_to_action(self, state: CheckersState, action_int: int) -> CheckersAction | None:
        return next(
            (action for action, code in self._action_codes(state).items() if code == action_int),
            None,
        )

    def legal_actions_mask(self, state: CheckersState) -> list[int]:
        mask = [0] * self.ACTION_SLOTS
        for code in self._action_codes(state).values():
            mask[code] = 1
        return mask

    def observation(self, state: CheckersState, player_id: int) -> Any:
        return {
            "board": [row[:] for row in state.board],
            "current": state.current,
            "viewer": player_id,
            "ply": state.ply_count,
            "non_progress_plies": state.non_progress_plies,
            "endgame_plies_remaining": None
            if state.endgame_deadline is None
            else state.endgame_deadline - state.ply_count,
            "repetition": [(key, count) for key, count in state.repetition.items()],
        }

    def observation_tensor(self, state: CheckersState, player_id: int) -> list[float]:
        out: list[float] = []
        for row in state.board:
            for piece in row:
                for value in range(5):
                    out.append(1.0 if piece == value else 0.0)
        out.append(1.0 if state.current == player_id else 0.0)
        out.extend(
            [
                state.non_progress_plies / self.DRAW_NON_PROGRESS_PLIES,
                state.current_repetition_count / 3.0,
                -1.0
                if state.endgame_deadline is None
                else (state.endgame_deadline - state.ply_count) / 32.0,
            ]
        )
        return out

    def state_key(self, state: CheckersState) -> Any:
        return (
            state.position_key(),
            state.non_progress_plies,
            None if state.endgame_deadline is None else state.endgame_deadline - state.ply_count,
            frozenset(state.repetition.items()),
        )

    def tree_reuse_key(self, state: CheckersState) -> Any:
        return self.state_key(state)

    def information_state_key(self, state: CheckersState, player_id: int) -> Any:
        return self.state_key(state)

    def render_state(self, state: CheckersState) -> str:
        symbols = ".wbWB"
        lines = ["   " + " ".join(str(c) for c in range(10))]
        lines.extend(
            f"{r:2} " + " ".join(symbols[p] for p in row) for r, row in enumerate(state.board)
        )
        lines.append(f"Current: P{state.current} | ply {state.ply_count}")
        return "\n".join(lines)
