"""Mutable game state: grid, current player, terminal outcome."""

from __future__ import annotations

from dataclasses import dataclass, field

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
    _player_masks: list[int] = field(default_factory=lambda: [0, 0], repr=False)
    _heights: list[int] = field(default_factory=list, repr=False)
    _move_count: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        # Engine-created states start empty, while some data loaders construct
        # a populated grid directly. Build the compact representation once.
        if len(self._heights) != self.cols:
            self._rebuild_bitboards()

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

    def _bit_index(self, row: int, col: int) -> int:
        """Sentinel-column bit index for ``(row, col)``."""
        return col * (self.rows + 1) + (self.rows - 1 - row)

    def _rebuild_bitboards(self) -> None:
        masks = [0, 0]
        heights = [0] * self.cols
        move_count = 0
        for col in range(self.cols):
            for row in range(self.rows - 1, -1, -1):
                cell = self.grid[row][col]
                if cell == EMPTY:
                    continue
                masks[cell - 1] |= 1 << self._bit_index(row, col)
                heights[col] += 1
                move_count += 1
        self._player_masks = masks
        self._heights = heights
        self._move_count = move_count

    def _column_cache_is_consistent(self, col: int) -> bool:
        """Cheap guard for legacy callers that mutate ``grid`` directly."""
        height = self._heights[col]
        if not 0 <= height <= self.rows:
            return False
        row = self.rows - 1 - height
        if row >= 0 and self.grid[row][col] != EMPTY:
            return False
        if row + 1 < self.rows and self.grid[row + 1][col] == EMPTY:
            return False
        return True

    def player_mask(self, player_id: int) -> int:
        return self._player_masks[player_id]

    def mirrored_mask(self, mask: int) -> int:
        """Reflect a bitboard horizontally without scanning board cells."""
        stride = self.rows + 1
        column_bits = (1 << self.rows) - 1
        mirrored = 0
        for col in range(self.cols):
            segment = (mask >> (col * stride)) & column_bits
            mirrored |= segment << ((self.cols - 1 - col) * stride)
        return mirrored

    def _mask_has_win(self, mask: int) -> bool:
        stride = self.rows + 1
        for shift in (1, stride, stride - 1, stride + 1):
            if self.connect == 4:
                pair = mask & (mask >> shift)
                if pair & (pair >> (2 * shift)):
                    return True
                continue
            aligned = mask
            for step in range(1, self.connect):
                aligned &= mask >> (step * shift)
            if aligned:
                return True
        return False

    def drop_row(self, col: int) -> int:
        """Row index (bottom-most empty) in this column, or -1 if full."""
        if not (0 <= col < self.cols):
            return -1
        height = self._heights[col]
        row = self.rows - 1 - height
        if (
            not 0 <= height <= self.rows
            or (row >= 0 and self.grid[row][col] != EMPTY)
            or (row + 1 < self.rows and self.grid[row + 1][col] == EMPTY)
        ):
            self._rebuild_bitboards()
            height = self._heights[col]
        return -1 if height >= self.rows else self.rows - 1 - height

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
        bit = 1 << self._bit_index(r, c)
        player_id = player_cell - 1
        if not self._player_masks[player_id] & bit:
            self._rebuild_bitboards()
        return self._mask_has_win(self._player_masks[player_id])

    def _board_full(self) -> bool:
        return self._move_count >= self.rows * self.cols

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
        bit = 1 << self._bit_index(r, col)
        self._player_masks[who] |= bit
        self._heights[col] += 1
        self._move_count += 1
        if self._mask_has_win(self._player_masks[who]):
            self._winner = who
        elif self._board_full():
            self._draw = True
        else:
            self.current = 1 - who
        return (r, col, who)

    def undo_move(self, token: UndoToken) -> None:
        r, col, who = token
        self.grid[r][col] = EMPTY
        self._player_masks[who] &= ~(1 << self._bit_index(r, col))
        self._heights[col] -= 1
        self._move_count -= 1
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
            _player_masks=list(self._player_masks),
            _heights=list(self._heights),
            _move_count=self._move_count,
        )
