"""
Tile domain objects for Kingdomino.

48 domino tiles, each with two halves having a terrain type and crowns.
Terrain matching: same terrain or castle matches anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Terrain(IntEnum):
    WHEAT = 0
    FOREST = 1
    WATER = 2
    GRASS = 3
    SWAMP = 4
    MINE = 5
    CASTLE = 6


TERRAIN_NAMES = ("wheat", "forest", "water", "grass", "swamp", "mine", "castle")

_TERRAIN_FROM_STR: dict[str, Terrain] = {n: Terrain(i) for i, n in enumerate(TERRAIN_NAMES)}

# Pre-computed match matrix: castle matches everything, same terrain matches.
_MATCH = tuple(
    t1 == Terrain.CASTLE or t2 == Terrain.CASTLE or t1 == t2 for t1 in range(7) for t2 in range(7)
)


def terrains_match(a: Terrain, b: Terrain) -> bool:
    return _MATCH[a * 7 + b]


class TileHalf:
    __slots__ = ("terrain", "crowns")

    def __init__(self, terrain: Terrain, crowns: int = 0) -> None:
        self.terrain = terrain
        self.crowns = crowns

    def matches(self, other: TileHalf) -> bool:
        return _MATCH[self.terrain * 7 + other.terrain]

    def __repr__(self) -> str:
        c = f"+{self.crowns}" if self.crowns else ""
        return f"{TERRAIN_NAMES[self.terrain]}{c}"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TileHalf):
            return NotImplemented
        return self.terrain == other.terrain and self.crowns == other.crowns

    def __hash__(self) -> int:
        return hash((self.terrain, self.crowns))


# Rotation data: (swap_halves, dx, dy)
ROTATION_DATA: tuple[tuple[bool, int, int], ...] = (
    (False, 1, 0),  # 0°  horizontal
    (False, 0, 1),  # 90° vertical down
    (True, 1, 0),  # 180° horizontal flip
    (True, 0, 1),  # 270° vertical up
)


@dataclass(eq=False)
class Tile:
    tile_id: int
    left: TileHalf
    right: TileHalf
    rotation: int = 0  # 0-3

    def get_positions(self, bx: int, by: int) -> list[tuple[int, int, TileHalf]]:
        swap, dx, dy = ROTATION_DATA[self.rotation % 4]
        if swap:
            return [(bx, by, self.right), (bx + dx, by + dy, self.left)]
        return [(bx, by, self.left), (bx + dx, by + dy, self.right)]

    def total_crowns(self) -> int:
        return self.left.crowns + self.right.crowns

    def at_rotation(self, r: int) -> Tile:
        r4 = r % 4
        cache = _ORIENTATION_CACHE.get(self.tile_id)
        if cache is not None:
            return cache[r4]
        return Tile(self.tile_id, self.left, self.right, r4)

    def __hash__(self) -> int:
        return hash(self.tile_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Tile):
            return NotImplemented
        return self.tile_id == other.tile_id

    def __repr__(self) -> str:
        return f"Tile({self.tile_id}: {self.left}|{self.right} r{self.rotation})"


# ---------------------------------------------------------------------------
# Built-in tile definitions (no external file dependency)
# ---------------------------------------------------------------------------

_TILE_DEFS: list[tuple[int, str, str, int, int]] = [
    # (id, left_terrain, right_terrain, crowns_left, crowns_right)
    (1, "wheat", "wheat", 0, 0),
    (2, "wheat", "wheat", 0, 0),
    (3, "forest", "forest", 0, 0),
    (4, "forest", "forest", 0, 0),
    (5, "forest", "forest", 0, 0),
    (6, "forest", "forest", 0, 0),
    (7, "water", "water", 0, 0),
    (8, "water", "water", 0, 0),
    (9, "water", "water", 0, 0),
    (10, "grass", "grass", 0, 0),
    (11, "grass", "grass", 0, 0),
    (12, "swamp", "swamp", 0, 0),
    (13, "wheat", "forest", 0, 0),
    (14, "wheat", "water", 0, 0),
    (15, "wheat", "grass", 0, 0),
    (16, "wheat", "swamp", 0, 0),
    (17, "forest", "water", 0, 0),
    (18, "forest", "grass", 0, 0),
    (19, "wheat", "forest", 1, 0),
    (20, "wheat", "water", 1, 0),
    (21, "wheat", "grass", 1, 0),
    (22, "wheat", "swamp", 1, 0),
    (23, "wheat", "mine", 1, 0),
    (24, "forest", "wheat", 1, 0),
    (25, "forest", "wheat", 1, 0),
    (26, "forest", "wheat", 1, 0),
    (27, "forest", "wheat", 1, 0),
    (28, "forest", "water", 1, 0),
    (29, "forest", "grass", 1, 0),
    (30, "water", "wheat", 1, 0),
    (31, "water", "wheat", 1, 0),
    (32, "water", "forest", 1, 0),
    (33, "water", "forest", 1, 0),
    (34, "water", "forest", 1, 0),
    (35, "water", "forest", 1, 0),
    (36, "wheat", "grass", 0, 1),
    (37, "water", "grass", 0, 1),
    (38, "wheat", "swamp", 0, 1),
    (39, "grass", "swamp", 0, 1),
    (40, "mine", "wheat", 1, 0),
    (41, "wheat", "grass", 0, 2),
    (42, "water", "grass", 0, 2),
    (43, "wheat", "swamp", 0, 2),
    (44, "grass", "swamp", 0, 2),
    (45, "mine", "wheat", 2, 0),
    (46, "swamp", "mine", 0, 2),
    (47, "swamp", "mine", 0, 2),
    (48, "wheat", "mine", 0, 3),
]


_ORIENTATION_CACHE: dict[int, tuple[Tile, Tile, Tile, Tile]] = {}


def _populate_orientation_cache(tiles: list[Tile]) -> None:
    """Pre-compute all 4 rotations for each tile.

    The comprehension produces exactly four rotations (``range(4)``) so
    the cached tuple always has length 4. Spelling the fixed shape out
    as a 4-tuple (rather than ``tuple(...)``) lets mypy infer the
    ``Tuple[Tile, Tile, Tile, Tile]`` declared in ``_ORIENTATION_CACHE``
    and removes the prior ``# type: ignore[assignment]`` (T3 in
    docs/archive/REFACTOR.md).
    """
    for t in tiles:
        if t.tile_id not in _ORIENTATION_CACHE:
            _ORIENTATION_CACHE[t.tile_id] = (
                Tile(t.tile_id, t.left, t.right, 0),
                Tile(t.tile_id, t.left, t.right, 1),
                Tile(t.tile_id, t.left, t.right, 2),
                Tile(t.tile_id, t.left, t.right, 3),
            )


def clear_orientation_cache() -> None:
    _ORIENTATION_CACHE.clear()


def make_all_tiles() -> list[Tile]:
    """Create the full set of 48 Kingdomino tiles."""
    tiles = []
    for tid, lt, rt, cl, cr in _TILE_DEFS:
        tiles.append(
            Tile(
                tile_id=tid,
                left=TileHalf(_TERRAIN_FROM_STR[lt], cl),
                right=TileHalf(_TERRAIN_FROM_STR[rt], cr),
            )
        )
    _populate_orientation_cache(tiles)
    return tiles
