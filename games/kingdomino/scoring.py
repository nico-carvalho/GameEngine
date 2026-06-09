"""
Scoring for Kingdomino.

Detects connected terrain domains via BFS and computes scores.
Each domain scores: size × crowns. Bonuses for centered castle and
all tiles placed.
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

from games.kingdomino.board import Board
from games.kingdomino.tiles import Terrain

BONUS_EMPIRE = 10
BONUS_HARMONIE = 5

DomainInfo = Tuple[int, int, int, int]  # (terrain_value, size, crowns, score)


def find_domains(board: Board) -> List[DomainInfo]:
    """BFS flood-fill to find connected terrain domains.

    Returns list of (terrain_value, size, crowns, score).
    Uses a dirty-flag cache on the Board object so repeated calls on an
    unchanged board return instantly.
    """
    cached = board._domains_cache
    if cached is not None:
        return cached

    visited: Set[Tuple[int, int]] = set()
    domains: List[DomainInfo] = []
    castle = Terrain.CASTLE

    for pos, placed in board.grid.items():
        if pos in visited:
            continue
        terrain = placed.half.terrain
        if terrain == castle:
            visited.add(pos)
            continue

        queue = [pos]
        idx = 0
        cells = 0
        crowns = 0

        while idx < len(queue):
            p = queue[idx]
            idx += 1
            if p in visited:
                continue
            cell = board.grid.get(p)
            if cell is None or cell.half.terrain != terrain:
                continue
            visited.add(p)
            cells += 1
            crowns += cell.half.crowns
            cx, cy = p
            for nb in ((cx, cy - 1), (cx, cy + 1), (cx - 1, cy), (cx + 1, cy)):
                if nb not in visited:
                    queue.append(nb)

        if cells:
            domains.append((int(terrain), cells, crowns, cells * crowns))

    board._domains_cache = domains
    return domains


def calculate_score(board: Board) -> Dict[str, int]:
    """Full score with bonuses."""
    domain_list = find_domains(board)
    domain_total = sum(d[3] for d in domain_list)
    empire = BONUS_EMPIRE if board.is_castle_centered else 0
    harmonie = BONUS_HARMONIE if board.is_complete else 0
    return {
        "domains": domain_list,
        "domain_total": domain_total,
        "empire_du_milieu": empire,
        "harmonie": harmonie,
        "total": domain_total + empire + harmonie,
    }


def score_fast(board: Board) -> int:
    """Domain total only (no bonuses) - fast path for AI."""
    return sum(d[3] for d in find_domains(board))
