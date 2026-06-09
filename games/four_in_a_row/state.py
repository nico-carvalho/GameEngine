"""Mutable game state: grid, current player, terminal outcome."""

from __future__ import annotations

from dataclasses import dataclass

EMPTY = 0

DEFAULT_ROWS = 6
DEFAULT_COLS = 7
DEFAULT_CONNECT = 4

UndoToken = tuple[int, int, int]  # (row, col, moving_player_id)


@dataclass
class FourInARowState:
    """6×7 grid: row 0 is the top, row (rows-1) is the bottom. Discs fall."""

    grid: list[list[int]]
    rows: int
    cols: int
    connect: int
    current: int
    _winner: int | None = None
    _draw: bool = False

    @classmethod
    def new_game(
        cls,
        rows: int = DEFAULT_ROWS,
        cols: int = DEFAULT_COLS,
        connect: int = DEFAULT_CONNECT,
    ) -> FourInARowState:
        g = [[EMPTY for _ in range(cols)] for _ in range(rows)]
        return cls(
            grid=g, rows=rows, cols=cols, connect=connect, current=0
        )

    @property
    def is_over(self) -> bool:
        return self._winner is not None or self._draw

    @property
    def winner(self) -> int | None:
        return self._winner

    @property
    def is_draw(self) -> bool:
        return self._draw

    @staticmethod
    def _cell_for_player(player_id: int) -> int:
        return player_id + 1

    def drop_row(self, col: int) -> int:
        """Row index (bottom-most empty) in this column, or -1 if full."""
        if not (0 <= col < self.cols):
            return -1
        for r in range(self.rows - 1, -1, -1):
            if self.grid[r][col] == EMPTY:
                return r
        return -1

    def is_playable_empty(self, row: int, col: int) -> bool:
        """True when the next disc in *col* would occupy ``(row, col)``."""
        return self.drop_row(col) == row

    def _drop_row(self, col: int) -> int:
        """Compatibility wrapper for older callers."""
        return self.drop_row(col)

    def _has_win_at(self, r: int, c: int) -> bool:
        player_cell = self.grid[r][c]
        if player_cell == EMPTY:
            return False
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            n = 1
            for sgn in (1, -1):
                cr, cc = r + sgn * dr, c + sgn * dc
                while (
                    0 <= cr < self.rows
                    and 0 <= cc < self.cols
                    and self.grid[cr][cc] == player_cell
                ):
                    n += 1
                    cr += sgn * dr
                    cc += sgn * dc
            if n >= self.connect:
                return True
        return False

    def _board_full(self) -> bool:
        return all(self.grid[0][c] != EMPTY for c in range(self.cols))

    def legal_moves(self) -> list[int]:
        if self.is_over:
            return []
        return [c for c in range(self.cols) if self.grid[0][c] == EMPTY]

    def apply_move(self, col: int) -> UndoToken:
        if self.is_over:
            raise ValueError("Game is over")
        r = self.drop_row(col)
        if r < 0:
            raise ValueError(f"Column {col} is full")
        who = self.current
        self.grid[r][col] = self._cell_for_player(who)
        if self._has_win_at(r, col):
            self._winner = who
        elif self._board_full():
            self._draw = True
        else:
            self.current = 1 - who
        return (r, col, who)

    def undo_move(self, token: UndoToken) -> None:
        r, col, who = token
        self.grid[r][col] = EMPTY
        self._winner = None
        self._draw = False
        self.current = who

    def copy(self) -> FourInARowState:
        return FourInARowState(
            grid=[row[:] for row in self.grid],
            rows=self.rows,
            cols=self.cols,
            connect=self.connect,
            current=self.current,
            _winner=self._winner,
            _draw=self._draw,
        )
