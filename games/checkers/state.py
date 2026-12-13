"""Mutable state and value objects for international draughts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

EMPTY = 0
P0_MAN, P1_MAN = 1, 2
P0_KING, P1_KING = 3, 4

Square = tuple[int, int]


@dataclass(frozen=True, slots=True)
class CheckersAction:
    """A complete move; capture paths contain every landing square."""

    path: tuple[Square, ...]
    captures: tuple[Square, ...] = ()

    def __post_init__(self) -> None:
        if len(self.path) < 2:
            raise ValueError("A checkers action needs an origin and a destination")


PositionKey = tuple[tuple[tuple[int, ...], ...], int]


@dataclass
class CheckersState:
    board: list[list[int]]
    current: int = 0
    ply_count: int = 0
    non_progress_plies: int = 0
    version: int = 0
    repetition: dict[PositionKey, int] = field(default_factory=dict)
    current_repetition_count: int = 1
    endgame_deadline: int | None = None
    _legal_cache_key: Any = field(default=None, repr=False, compare=False)
    _legal_cache: tuple[CheckersAction, ...] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.update_endgame_deadline()

    def update_endgame_deadline(self) -> None:
        """FMJD 6.3/6.4: captures may shorten, but never restart, the clock."""
        counts = [0] * 5
        for row in self.board:
            for piece in row:
                counts[piece] += 1
        for king, other_king, other_man in ((P0_KING, P1_KING, P1_MAN), (P1_KING, P0_KING, P0_MAN)):
            own_man = P0_MAN if king == P0_KING else P1_MAN
            total = counts[other_king] + counts[other_man]
            if counts[king] == 1 and counts[own_man] == 0 and counts[other_king] >= 1:
                moves = 5 if total <= 2 else 16 if total == 3 else None
                if total == 3:
                    diagonal = [self.board[row][9 - row] for row in range(10)]
                    if diagonal.count(king) == 1 and sum(piece != EMPTY for piece in diagonal) == 1:
                        moves = 5
                if moves is not None:
                    deadline = self.ply_count + 2 * moves
                    self.endgame_deadline = (
                        min(self.endgame_deadline, deadline)
                        if self.endgame_deadline is not None
                        else deadline
                    )

    @classmethod
    def new_game(cls) -> CheckersState:
        board = [[EMPTY] * 10 for _ in range(10)]
        for row in range(4):
            for col in range(10):
                if (row + col) % 2 == 1:
                    board[row][col] = P1_MAN
        for row in range(6, 10):
            for col in range(10):
                if (row + col) % 2 == 1:
                    board[row][col] = P0_MAN
        state = cls(board=board)
        state.repetition[state.position_key()] = 1
        return state

    def position_key(self) -> PositionKey:
        return (tuple(tuple(row) for row in self.board), self.current)

    def copy(self) -> CheckersState:
        return CheckersState(
            board=[row[:] for row in self.board],
            current=self.current,
            ply_count=self.ply_count,
            non_progress_plies=self.non_progress_plies,
            version=self.version,
            repetition=dict(self.repetition),
            current_repetition_count=self.current_repetition_count,
            endgame_deadline=self.endgame_deadline,
            _legal_cache_key=self._legal_cache_key,
            _legal_cache=self._legal_cache,
        )
