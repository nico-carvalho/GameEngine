"""Cheap Kingdomino rollout policy for MCTS-style simulations."""

from __future__ import annotations

import random
from typing import Any

from games.kingdomino.state import KingdominoState, Phase

_DRAFT_TOP_K = 2


def heuristic_rollout_policy(
    game: Any,
    state: KingdominoState,
    rng: random.Random,
) -> Any:
    """Choose a rollout action without allocating full placement lists."""

    if state.phase == Phase.DRAFT:
        top: list[tuple[float, int]] = []
        for idx, slot in enumerate(state.draft_slots):
            if not slot.available:
                continue
            tile = slot.tile
            score = tile.tile_id + 6.0 * (tile.left.crowns + tile.right.crowns)
            _insert_top_draft(top, (score, idx))
        if not top:
            return None
        if len(top) > 1 and rng.random() < 0.10:
            return ("SELECT", top[rng.randrange(len(top))][1])
        return ("SELECT", top[0][1])

    if state.phase == Phase.PLACEMENT:
        pid, tile = state.placement_queue[state.placement_idx]
        board = state.players[pid].board
        placement = board.best_rollout_placement(tile, rng)
        if placement is None:
            return ("DISCARD",)
        x, y, rotation = placement
        return ("PLACE", x, y, rotation)

    return None


def _insert_top_draft(
    top: list[tuple[float, int]],
    item: tuple[float, int],
) -> None:
    if len(top) < _DRAFT_TOP_K:
        top.append(item)
        top.sort(reverse=True)
    elif item[0] > top[-1][0]:
        top[-1] = item
        top.sort(reverse=True)
