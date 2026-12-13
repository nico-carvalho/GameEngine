"""4-in-a-row (Connect 4): Game interface."""

from __future__ import annotations

import random as _random
from collections.abc import Callable
from typing import Any

from algorithms.constants import ALPHABETA_DEPTH_BY_GAME, heuristic_to_reward
from engine.game import Game, GameType
from games.four_in_a_row.evaluation import evaluate
from games.four_in_a_row.state import (
    DEFAULT_COLS,
    DEFAULT_CONNECT,
    DEFAULT_ROWS,
    FourInARowState,
    UndoToken,
)

Action = int  # column index 0 .. cols-1


class FourInARowGame(Game[FourInARowState, int]):
    """Two players drop discs into a vertical grid. First to connect four wins."""

    def __init__(
        self,
        rows: int = DEFAULT_ROWS,
        cols: int = DEFAULT_COLS,
        connect: int = DEFAULT_CONNECT,
        seed: int | None = None,
    ) -> None:
        if rows < 4 or cols < 4 or connect < 4:
            raise ValueError("rows, cols, and connect must be at least 4")
        if connect > rows and connect > cols:
            raise ValueError("connect length cannot be achieved on this board")
        self._rows = rows
        self._cols = cols
        self._connect = connect
        self._seed = seed  # API symmetry; game is fully deterministic

    @property
    def board_rules(self) -> dict[str, int]:
        return {"rows": self._rows, "cols": self._cols, "connect": self._connect}

    @property
    def name(self) -> str:
        return "4 in a Row"

    @property
    def num_players(self) -> int:
        return 2

    @property
    def min_players(self) -> int:
        return 2

    @property
    def max_players(self) -> int:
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
        return self._rows * self._cols

    def recommended_alphabeta_depth(self) -> int:
        return ALPHABETA_DEPTH_BY_GAME["four_in_a_row"]

    @property
    def num_distinct_actions(self) -> int:
        return self._cols

    def initial_state(self) -> FourInARowState:
        return FourInARowState.new_game(rows=self._rows, cols=self._cols, connect=self._connect)

    def clone_state(self, state: FourInARowState) -> FourInARowState:
        return state.copy()

    def current_player(self, state: FourInARowState) -> int:
        return state.current

    def legal_actions(self, state: FourInARowState) -> list[int]:
        return state.legal_moves()

    def default_rollout_policy(
        self,
    ) -> Callable[[Game, FourInARowState, _random.Random], int | None]:
        from games.four_in_a_row.rollout import heuristic_rollout_policy

        return heuristic_rollout_policy

    def apply_action(self, state: FourInARowState, action: int) -> UndoToken:
        if not isinstance(action, int):
            raise TypeError("Action must be an integer column index")
        return state.apply_move(action)

    def undo_action(self, state: FourInARowState, undo_token: UndoToken) -> None:
        state.undo_move(undo_token)

    def is_terminal(self, state: FourInARowState) -> bool:
        return state.is_over

    def rewards(self, state: FourInARowState) -> dict[int, float]:
        if not state.is_over:
            return {0: 0.0, 1: 0.0}
        if state.is_draw:
            return {0: 0.5, 1: 0.5}
        w = state.winner
        assert w is not None
        return {0: 1.0 if w == 0 else 0.0, 1: 1.0 if w == 1 else 0.0}

    def heuristic(self, state: FourInARowState, player_id: int) -> float:
        return evaluate(self, state, player_id)

    heuristic.symmetry_invariant = True  # type: ignore[attr-defined]

    def search_leaf_rewards(self, state: FourInARowState) -> dict[int, float]:
        if state.is_over:
            return self.rewards(state)
        h0 = self.heuristic_fast(state, 0)
        return {
            0: heuristic_to_reward(h0),
            1: heuristic_to_reward(-h0),
        }

    def mcts_rollout_extension(self, state: FourInARowState, base_depth: int) -> int:
        del base_depth
        remaining = state.rows * state.cols - state._move_count
        if remaining <= 4:
            return remaining
        current = state.current
        if self._winning_columns_for_player(state, current) or self._winning_columns_for_player(
            state, 1 - current
        ):
            return 2
        return 0

    def _winning_columns_for_player(
        self,
        state: FourInARowState,
        player_id: int,
    ) -> set[int]:
        """Return columns where ``player_id`` wins immediately."""

        if state.is_over:
            return set()
        wins: set[int] = set()
        player_mask = state.player_mask(player_id)
        for col in range(state.cols):
            row = state.drop_row(col)
            if row < 0:
                continue
            bit = 1 << state._bit_index(row, col)
            if state._mask_has_win(player_mask | bit):
                wins.add(col)
        return wins

    def policy_priors(
        self,
        state: FourInARowState,
        player_id: int,
        actions: list[int],
    ) -> dict[int, float]:
        """Tactical priors for PUCT-style search.

        Connect-style games are brittle under uniform rollout guidance:
        one-ply wins and blocks dominate. These priors are intentionally
        cheap and public-information-only, using apply/undo over at most
        seven legal columns.
        """
        if not actions:
            return {}

        current = state.current
        opp = 1 - current
        center = (state.cols - 1) / 2.0

        def center_bonus(col: int) -> float:
            return 1.0 - (abs(col - center) / max(center, 1.0))

        opponent_threats = self._winning_columns_for_player(state, opp)
        scores: dict[int, float] = {}
        for action in actions:
            undo = state.apply_move(action)
            try:
                if state.winner == current:
                    scores[action] = 100.0
                    continue
                if state.is_draw:
                    scores[action] = 1.0 + center_bonus(action)
                    continue

                opponent_replies = self._winning_columns_for_player(
                    state,
                    state.current,
                )
                if opponent_replies:
                    scores[action] = 0.05 + 0.01 * center_bonus(action)
                    continue

                score = 1.0 + 0.75 * center_bonus(action)
                if action in opponent_threats:
                    score += 20.0
                # Slightly prefer lower, more stable placements.
                row = undo[0]
                score += 0.05 * (state.rows - row)
                scores[action] = score
            finally:
                state.undo_move(undo)

        total = sum(scores.values())
        if total <= 0.0:
            p = 1.0 / len(actions)
            return {action: p for action in actions}
        return {action: score / total for action, score in scores.items()}

    def forced_action(
        self,
        state: FourInARowState,
        player_id: int,
        actions: list[int],
    ) -> int | None:
        """Return immediate wins or a single forced block."""

        if not actions or state.is_over:
            return None
        current = state.current
        center = (state.cols - 1) / 2.0
        my_wins = self._winning_columns_for_player(state, current)
        legal_wins = [action for action in actions if action in my_wins]
        if legal_wins:
            return min(legal_wins, key=lambda action: abs(action - center))

        opponent_wins = self._winning_columns_for_player(state, 1 - current)
        legal_blocks = [action for action in actions if action in opponent_wins]
        if len(legal_blocks) == 1:
            return legal_blocks[0]
        return None

    @staticmethod
    def move_ordering(
        game: Game,
        state: FourInARowState,
        actions: list[int],
    ) -> list[int]:
        """Order tactical moves before quiet center-column moves.

        Connect-style games are dominated by one-ply tactics: take a win,
        otherwise avoid handing the opponent a direct win. Ordering those
        moves first makes alpha-beta much more effective without changing
        the legal action set.
        """
        center = (state.cols - 1) / 2.0

        def score(action: int) -> tuple[int, float, int]:
            who = state.current
            undo = state.apply_move(action)
            try:
                if state.winner == who:
                    return (3, -abs(action - center), -action)
                opponent_has_reply_win = (
                    bool(game._winning_columns_for_player(state, state.current))
                    if isinstance(game, FourInARowGame) and not state.is_over
                    else False
                )
                if opponent_has_reply_win:
                    return (0, -abs(action - center), -action)
                return (2, -abs(action - center), -action)
            finally:
                state.undo_move(undo)

        return sorted(actions, key=score, reverse=True)

    def action_to_int(self, state: FourInARowState, action: int) -> int:
        return int(action)

    def int_to_action(self, state: FourInARowState, action_int: int) -> int | None:
        if not (0 <= action_int < self._cols):
            return None
        if action_int not in state.legal_moves():
            return None
        return action_int

    def observation(self, state: FourInARowState, player_id: int) -> Any:
        return {
            "grid": [row[:] for row in state.grid],
            "current": state.current,
            "viewer": player_id,
        }

    def observation_string(self, state: FourInARowState, player_id: int) -> str:
        return self.render_state(state)

    def observation_tensor(self, state: FourInARowState, player_id: int) -> list[float]:
        """Per-cell one-hot: empty, my disc, opponent disc (relative to player_id)."""
        t: list[float] = []
        for r in range(state.rows):
            for c in range(state.cols):
                v = state.grid[r][c]
                if v == 0:
                    t.extend([1.0, 0.0, 0.0])
                elif v == player_id + 1:
                    t.extend([0.0, 1.0, 0.0])
                else:
                    t.extend([0.0, 0.0, 1.0])
        t.append(1.0 if state.current == player_id else 0.0)
        t.append(0.0 if not state.is_over else 1.0)
        if state.is_over:
            t.append(1.0 if state.is_draw else 0.0)
            t.append(1.0 if state.winner == player_id else 0.0)
        else:
            t.append(0.0)
            t.append(0.0)
        return t

    def state_key(self, state: FourInARowState) -> tuple[int, int, int, int, bool] | None:
        p0_mask = state.player_mask(0)
        p1_mask = state.player_mask(1)
        reflected = (state.mirrored_mask(p0_mask), state.mirrored_mask(p1_mask))
        p0_mask, p1_mask = min((p0_mask, p1_mask), reflected)
        winner = -1 if state.winner is None else state.winner
        # A Game instance has fixed dimensions/connect length, so including
        # them would only enlarge every search-table key.
        return (p0_mask, p1_mask, state.current, winner, state.is_draw)

    def _state_key_is_reflected(self, state: FourInARowState) -> bool:
        masks = (state.player_mask(0), state.player_mask(1))
        reflected = (state.mirrored_mask(masks[0]), state.mirrored_mask(masks[1]))
        return reflected < masks

    def tree_reuse_key(
        self, state: FourInARowState
    ) -> tuple[int, int, int, int, int, int, int, bool]:
        winner = -1 if state.winner is None else state.winner
        return (
            state.rows,
            state.cols,
            state.connect,
            state.player_mask(0),
            state.player_mask(1),
            state.current,
            winner,
            state.is_draw,
        )

    def transposition_action_to_canonical(self, state: FourInARowState, action: int) -> int:
        return state.cols - 1 - action if self._state_key_is_reflected(state) else action

    def transposition_action_from_canonical(self, state: FourInARowState, action: int) -> int:
        return state.cols - 1 - action if self._state_key_is_reflected(state) else action

    def information_state_key(
        self,
        state: FourInARowState,
        player_id: int,
    ) -> tuple[int, int, int, int, int, int, int, bool] | None:
        return self.tree_reuse_key(state)

    def render_state(self, state: FourInARowState) -> str:
        lines: list[str] = []
        lines.append("  " + " ".join(str(c) for c in range(state.cols)))
        for r in range(state.rows):
            row_s = []
            for c in range(state.cols):
                v = state.grid[r][c]
                row_s.append("." if v == 0 else ("0" if v == 1 else "1"))
            lines.append(f"{r}| " + " ".join(row_s))
        lines.append(
            f"  Current: P{state.current}  {'Terminal' if state.is_over else 'In progress'}"
        )
        if state.is_over:
            if state.is_draw:
                lines.append("  Result: draw")
            else:
                lines.append(f"  Winner: P{state.winner}")
        return "\n".join(lines)

    def render_action(self, action: int) -> str:
        return f"Column {int(action)}"

    def parse_action(self, state: FourInARowState, text: str) -> int | None:
        s = text.strip().lower()
        for prefix in ("column", "drop", "col"):
            if s.startswith(prefix):
                s = s[len(prefix) :].strip()
        try:
            col = int(s)
        except ValueError:
            return None
        if col in state.legal_moves():
            return col
        return None

    def serialize_state(self, state: FourInARowState) -> str:
        return self.render_state(state)
