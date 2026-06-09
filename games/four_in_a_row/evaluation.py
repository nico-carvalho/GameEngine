"""Heuristic evaluation for 4-in-a-row (Connect 4 style threat counting)."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Dict, Optional

if TYPE_CHECKING:
    from games.four_in_a_row.game import FourInARowGame
    from games.four_in_a_row.state import FourInARowState

from games.four_in_a_row.state import EMPTY, FourInARowState

DEFAULT_WEIGHTS: Dict[str, float] = {
    "piece_center": 0.35,
    "empty_center": 0.02,
    "own_win": 10000.0,
    "own_threat_playable": 22.0,
    "own_threat": 8.0,
    "own_two": 4.0,
    "own_count": 0.15,
    "opp_win": 10000.0,
    "opp_threat_playable": 26.0,
    "opp_threat": 10.0,
    "opp_two": 5.0,
    "opp_count": 0.12,
    "scale": 30.0,
}


@lru_cache(maxsize=32)
def _windows_for_shape(
    rows: int,
    cols: int,
    connect: int,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    out: list[tuple[tuple[int, int], ...]] = []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for r in range(rows):
            for c in range(cols):
                path = []
                ok = True
                for i in range(connect):
                    rr, cc = r + i * dr, c + i * dc
                    if 0 <= rr < rows and 0 <= cc < cols:
                        path.append((rr, cc))
                    else:
                        ok = False
                        break
                if ok and len(path) == connect:
                    out.append(tuple(path))
    return tuple(out)


def _iter_windows(
    state: FourInARowState,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    return _windows_for_shape(state.rows, state.cols, state.connect)


@lru_cache(maxsize=16)
def _center_bonuses(cols: int) -> tuple[float, ...]:
    center = (cols - 1) / 2.0
    denom = max(1.0, center)
    return tuple(1.0 - abs(c - center) / denom for c in range(cols))


def _is_playable_empty(state: FourInARowState, row: int, col: int) -> bool:
    """True when the next disc in *col* would occupy (row, col)."""
    return state.is_playable_empty(row, col)


def _raw_score(
    state: FourInARowState,
    player_id: int,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    w = weights or DEFAULT_WEIGHTS
    my_cell = player_id + 1
    opp_cell = 1 - player_id + 1
    s = 0.0
    center_bonus_by_col = _center_bonuses(state.cols)
    drop_rows = [state.drop_row(c) for c in range(state.cols)]

    for r in range(state.rows):
        for c in range(state.cols):
            v = state.grid[r][c]
            if v == EMPTY:
                continue
            center_bonus = center_bonus_by_col[c]
            if v == my_cell:
                s += w["piece_center"] * center_bonus
            elif v == opp_cell:
                s -= w["piece_center"] * center_bonus

    for path in _iter_windows(state):
        my_n = 0
        op_n = 0
        em = 0
        playable_empty = False
        empty_center_sum = 0.0
        for rr, cc in path:
            v = state.grid[rr][cc]
            if v == my_cell:
                my_n += 1
            elif v == opp_cell:
                op_n += 1
            else:
                em += 1
                empty_center_sum += center_bonus_by_col[cc]
                if drop_rows[cc] == rr:
                    playable_empty = True
        if my_n and op_n:
            continue
        if my_n + op_n == 0:
            s += w["empty_center"] * empty_center_sum
        elif op_n == 0:
            if my_n == state.connect:
                s += w["own_win"]
            elif my_n == state.connect - 1 and em == 1:
                s += w["own_threat_playable"] if playable_empty else w["own_threat"]
            elif my_n == state.connect - 2 and em == 2:
                s += w["own_two"]
            elif my_n > 0:
                s += w["own_count"] * my_n
        elif my_n == 0:
            if op_n == state.connect:
                s -= w["opp_win"]
            elif op_n == state.connect - 1 and em == 1:
                s -= w["opp_threat_playable"] if playable_empty else w["opp_threat"]
            elif op_n == state.connect - 2 and em == 2:
                s -= w["opp_two"]
            elif op_n > 0:
                s -= w["opp_count"] * op_n
    return s


def evaluate(
    game: FourInARowGame,
    state: FourInARowState,
    player_id: int,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    if state.is_over:
        if state.is_draw:
            return 0.0
        w = state.winner
        assert w is not None
        if w == player_id:
            return 1.0
        return -1.0
    w = weights or DEFAULT_WEIGHTS
    raw = _raw_score(state, player_id, w)
    return max(-1.0, min(1.0, math.tanh(raw / max(1.0, w["scale"]))))
