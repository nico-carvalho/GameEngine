"""
Kingdom board for Kingdomino.

Each player has a board (grid) where tiles are placed around a central castle.
The board must fit within a 5x5 (standard) or 7x7 (grand) bounding box.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Set, Tuple

from games.kingdomino.tiles import (
    ROTATION_DATA,
    TERRAIN_NAMES,
    Terrain,
    Tile,
    TileHalf,
)

PlacementSkeleton = Tuple[int, int, int, int, int, int, int]
_PLACEMENT_SKELETON_CACHE: Dict[
    Tuple[int, int, int, int, int], Tuple[PlacementSkeleton, ...]
] = {}
_CASTLE_IDX = int(Terrain.CASTLE)
_ROLLOUT_TOP_K = 3


class PlacedHalf:
    """A tile half placed on the board grid."""
    __slots__ = ("half", "tile_id")

    def __init__(self, half: TileHalf, tile_id: int) -> None:
        self.half = half
        self.tile_id = tile_id


class Board:
    """A player's kingdom board.

    Coordinate system has the castle at (0, 0).
    """

    def __init__(self, size: int = 5) -> None:
        self.size = size
        self.grid: Dict[Tuple[int, int], PlacedHalf] = {}
        self.min_x = 0
        self.max_x = 0
        self.min_y = 0
        self.max_y = 0
        self.discarded_tiles: List[int] = []
        self._domains_cache: Optional[list] = None
        self._terrain_adjacent_cache: Optional[Tuple[Set[Tuple[int, int]], ...]] = None
        self._origin_candidates_cache: Optional[
            Dict[Tuple[int, int, int, int], Set[Tuple[int, int]]]
        ] = None
        self._half_quality_cache: Dict[Tuple[int, int, int, int], float] = {}
        self._placement_quality_cache: Dict[Tuple[int, ...], float] = {}
        self._symmetry_indices_cache: Optional[Tuple[int, ...]] = None

        # Place castle
        castle = TileHalf(Terrain.CASTLE, 0)
        self.grid[(0, 0)] = PlacedHalf(castle, 0)

    def can_place(self, tile: Tile, x: int, y: int) -> bool:
        swap, dx, dy = ROTATION_DATA[tile.rotation % 4]
        x2, y2 = x + dx, y + dy
        h0 = tile.right if swap else tile.left
        h1 = tile.left if swap else tile.right

        # Bounds check
        all_xs = (x, x2, self.min_x, self.max_x)
        all_ys = (y, y2, self.min_y, self.max_y)
        if max(all_xs) - min(all_xs) >= self.size:
            return False
        if max(all_ys) - min(all_ys) >= self.size:
            return False

        grid = self.grid
        if (x, y) in grid or (x2, y2) in grid:
            return False

        # At least one half must adjoin matching terrain
        for cx, cy, half in ((x, y, h0), (x2, y2, h1)):
            for nx, ny in ((cx, cy - 1), (cx, cy + 1), (cx - 1, cy), (cx + 1, cy)):
                nb = grid.get((nx, ny))
                if nb is not None and half.matches(nb.half):
                    return True
        return False

    def place_tile(self, tile: Tile, x: int, y: int) -> bool:
        if not self.can_place(tile, x, y):
            return False
        self._domains_cache = None
        self._terrain_adjacent_cache = None
        self._origin_candidates_cache = None
        self._half_quality_cache.clear()
        self._placement_quality_cache.clear()
        self._symmetry_indices_cache = None
        for px, py, half in tile.get_positions(x, y):
            self.grid[(px, py)] = PlacedHalf(half, tile.tile_id)
            self.min_x = min(self.min_x, px)
            self.max_x = max(self.max_x, px)
            self.min_y = min(self.min_y, py)
            self.max_y = max(self.max_y, py)
        return True

    def discard_tile(self, tile: Tile) -> None:
        self.discarded_tiles.append(tile.tile_id)

    def valid_placements(self, tile: Tile) -> List[Tuple[int, int, int]]:
        """Return list of (x, y, rotation) for all valid placements."""
        results: List[Tuple[int, int, int]] = []
        skeletons = _placement_skeletons(tile)
        for r, dx, dy, h0_terrain, h1_terrain, _, _ in skeletons:
            for cx, cy in self._candidate_origins_for_skeleton(
                dx, dy, h0_terrain, h1_terrain
            ):
                if self._can_place_skeleton(cx, cy, dx, dy, h0_terrain, h1_terrain):
                    results.append((cx, cy, r))
        return results

    def has_valid_placement(self, tile: Tile) -> bool:
        skeletons = _placement_skeletons(tile)
        for _, dx, dy, h0_terrain, h1_terrain, _, _ in skeletons:
            for cx, cy in self._candidate_origins_for_skeleton(
                dx, dy, h0_terrain, h1_terrain
            ):
                if self._can_place_skeleton(cx, cy, dx, dy, h0_terrain, h1_terrain):
                    return True
        return False

    def _can_place_fast(self, tile: Tile, x: int, y: int) -> bool:
        """Inlined can_place for hot loops (skips ROTATION_DATA lookup)."""
        _, dx, dy, h0_terrain, h1_terrain, _, _ = _placement_skeletons(tile)[tile.rotation]
        return self._can_place_skeleton(x, y, dx, dy, h0_terrain, h1_terrain)

    def _can_place_skeleton(
        self,
        x: int,
        y: int,
        dx: int,
        dy: int,
        h0_terrain: int,
        h1_terrain: int,
    ) -> bool:
        x2, y2 = x + dx, y + dy
        new_min_x = min(x, x2, self.min_x)
        new_max_x = max(x, x2, self.max_x)
        if new_max_x - new_min_x >= self.size:
            return False
        new_min_y = min(y, y2, self.min_y)
        new_max_y = max(y, y2, self.max_y)
        if new_max_y - new_min_y >= self.size:
            return False

        grid = self.grid
        if (x, y) in grid or (x2, y2) in grid:
            return False

        adjacent = self._terrain_adjacent_cache
        if adjacent is None:
            adjacent = self._build_terrain_adjacent_cells()
            self._terrain_adjacent_cache = adjacent
        return (
            (x, y) in adjacent[h0_terrain]
            or (x2, y2) in adjacent[h1_terrain]
        )

    def placement_quality(self, tile: Tile, x: int, y: int, rotation: int) -> float:
        """Cheap placement score for move ordering and rollout policy."""
        _, dx, dy, h0_terrain, h1_terrain, h0_crowns, h1_crowns = (
            _placement_skeletons(tile)[rotation % 4]
        )
        return self._placement_quality_skeleton(
            x, y, dx, dy, h0_terrain, h1_terrain, h0_crowns, h1_crowns
        )

    def best_rollout_placement(
        self,
        tile: Tile,
        rng: random.Random,
        epsilon: float = 0.12,
    ) -> Tuple[int, int, int] | None:
        """Return a good legal placement without allocating all placements."""

        top: List[Tuple[float, int, int, int]] = []
        skeletons = _placement_skeletons(tile)
        for r, dx, dy, h0_terrain, h1_terrain, h0_crowns, h1_crowns in skeletons:
            for cx, cy in self._candidate_origins_for_skeleton(
                dx, dy, h0_terrain, h1_terrain
            ):
                if not self._can_place_skeleton(cx, cy, dx, dy, h0_terrain, h1_terrain):
                    continue
                score = self._placement_quality_skeleton(
                    cx, cy, dx, dy, h0_terrain, h1_terrain, h0_crowns, h1_crowns
                )
                _insert_top_placement(top, (score, cx, cy, r))

        if not top:
            return None
        if len(top) > 1 and rng.random() < epsilon:
            _, x, y, rotation = top[rng.randrange(len(top))]
            return x, y, rotation
        _, x, y, rotation = top[0]
        return x, y, rotation

    def _placement_quality_skeleton(
        self,
        x: int,
        y: int,
        dx: int,
        dy: int,
        h0_terrain: int,
        h1_terrain: int,
        h0_crowns: int,
        h1_crowns: int,
    ) -> float:
        cache_key = (
            x,
            y,
            dx,
            dy,
            h0_terrain,
            h1_terrain,
            h0_crowns,
            h1_crowns,
        )
        cached = self._placement_quality_cache.get(cache_key)
        if cached is not None:
            return cached
        x2, y2 = x + dx, y + dy
        width = max(x, x2, self.max_x) - min(x, x2, self.min_x) + 1
        height = max(y, y2, self.max_y) - min(y, y2, self.min_y) + 1
        score = 0.45 * (h0_crowns + h1_crowns)
        score += self._half_quality(x, y, h0_terrain, h0_crowns)
        score += self._half_quality(x2, y2, h1_terrain, h1_crowns)
        if h0_terrain == h1_terrain:
            score += 0.25
        score -= 0.035 * (width * height)
        score -= 0.015 * (abs(x) + abs(y) + abs(x2) + abs(y2))
        self._placement_quality_cache[cache_key] = score
        return score

    def _half_quality(self, x: int, y: int, terrain: int, crowns: int) -> float:
        cache_key = (x, y, terrain, crowns)
        cached = self._half_quality_cache.get(cache_key)
        if cached is not None:
            return cached
        matches = 0
        neighbor_crowns = 0
        grid = self.grid
        for nx, ny in ((x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)):
            nb = grid.get((nx, ny))
            if nb is None:
                continue
            nb_terrain = int(nb.half.terrain)
            if terrain == _CASTLE_IDX or nb_terrain == _CASTLE_IDX or nb_terrain == terrain:
                matches += 1
                neighbor_crowns += nb.half.crowns
        quality = matches * (0.35 + 0.18 * crowns) + 0.25 * neighbor_crowns
        self._half_quality_cache[cache_key] = quality
        return quality

    def _candidate_origins_for_skeleton(
        self,
        dx: int,
        dy: int,
        h0_terrain: int,
        h1_terrain: int,
    ) -> Set[Tuple[int, int]]:
        """Origin cells that can satisfy the terrain adjacency rule.

        A legal placement must have either the origin half or offset half next
        to matching terrain. Building candidate origins directly from the
        terrain-adjacency cache avoids scanning broad two-hop cells for every
        rotation while keeping ``_can_place_skeleton`` as the final legality
        check.
        """
        adjacent = self._terrain_adjacent_cells()
        key = (dx, dy, h0_terrain, h1_terrain)
        if self._origin_candidates_cache is None:
            self._origin_candidates_cache = {}
        cached = self._origin_candidates_cache.get(key)
        if cached is not None:
            return cached
        origins = set(adjacent[h0_terrain])
        origins.update((x - dx, y - dy) for x, y in adjacent[h1_terrain])
        self._origin_candidates_cache[key] = origins
        return origins

    def _terrain_adjacent_cells(self) -> Tuple[Set[Tuple[int, int]], ...]:
        """Empty cells adjacent to each terrain type.

        Placement checks need to know whether either half touches matching
        terrain; caching terrain-indexed empty cells avoids repeated neighbor
        probes while generating rotation-specific origin candidates.
        """
        adjacent = self._terrain_adjacent_cache
        if adjacent is None:
            adjacent = self._build_terrain_adjacent_cells()
            self._terrain_adjacent_cache = adjacent
        return adjacent

    def _build_terrain_adjacent_cells(self) -> Tuple[Set[Tuple[int, int]], ...]:
        grid = self.grid
        adjacent = tuple(set() for _ in range(len(Terrain)))
        for (gx, gy), placed in grid.items():
            terrain_idx = int(placed.half.terrain)
            for nx, ny in ((gx, gy - 1), (gx, gy + 1), (gx - 1, gy), (gx + 1, gy)):
                if (nx, ny) in grid:
                    continue
                if terrain_idx == _CASTLE_IDX:
                    for cells in adjacent:
                        cells.add((nx, ny))
                else:
                    adjacent[terrain_idx].add((nx, ny))
                    adjacent[_CASTLE_IDX].add((nx, ny))
        return adjacent

    def symmetry_indices(self) -> Tuple[int, ...]:
        """Dihedral transforms that leave this labelled board unchanged."""
        if self._symmetry_indices_cache is not None:
            return self._symmetry_indices_cache
        labelled = {
            (x, y, int(cell.half.terrain), cell.half.crowns)
            for (x, y), cell in self.grid.items()
        }
        valid: List[int] = []
        for index in range(8):
            transformed = {
                (*_coordinate_variants(x, y)[index], terrain, crowns)
                for x, y, terrain, crowns in labelled
            }
            if transformed == labelled:
                valid.append(index)
        self._symmetry_indices_cache = tuple(valid)
        return self._symmetry_indices_cache

    @property
    def is_complete(self) -> bool:
        return len(self.discarded_tiles) == 0

    @property
    def is_castle_centered(self) -> bool:
        w = self.max_x - self.min_x + 1
        h = self.max_y - self.min_y + 1
        if w != self.size or h != self.size:
            return False
        cx = (self.min_x + self.max_x) // 2
        cy = (self.min_y + self.max_y) // 2
        return (cx, cy) == (0, 0)

    def remove_positions(self, positions: List[Tuple[int, int]]) -> None:
        """Remove placed halves at given positions (for undo)."""
        self._domains_cache = None
        self._terrain_adjacent_cache = None
        self._origin_candidates_cache = None
        self._half_quality_cache.clear()
        self._placement_quality_cache.clear()
        self._symmetry_indices_cache = None
        for pos in positions:
            self.grid.pop(pos, None)

    def recalculate_bounds(self) -> None:
        if not self.grid:
            self.min_x = self.max_x = self.min_y = self.max_y = 0
            return
        xs = [p[0] for p in self.grid]
        ys = [p[1] for p in self.grid]
        self.min_x, self.max_x = min(xs), max(xs)
        self.min_y, self.max_y = min(ys), max(ys)

    def copy(self) -> Board:
        b = Board.__new__(Board)
        b.size = self.size
        b.grid = dict(self.grid)
        b.min_x, b.max_x = self.min_x, self.max_x
        b.min_y, b.max_y = self.min_y, self.max_y
        b.discarded_tiles = list(self.discarded_tiles)
        b._domains_cache = self._domains_cache
        b._terrain_adjacent_cache = self._terrain_adjacent_cache
        b._origin_candidates_cache = self._origin_candidates_cache
        b._half_quality_cache = dict(self._half_quality_cache)
        b._placement_quality_cache = dict(self._placement_quality_cache)
        b._symmetry_indices_cache = self._symmetry_indices_cache
        return b

    def render(self) -> str:
        lines = []
        for y in range(self.min_y, self.max_y + 1):
            row = []
            for x in range(self.min_x, self.max_x + 1):
                cell = self.grid.get((x, y))
                if cell is None:
                    row.append("  .  ")
                else:
                    t = TERRAIN_NAMES[cell.half.terrain][:3].upper()
                    c = f"+{cell.half.crowns}" if cell.half.crowns else "  "
                    row.append(f"[{t}{c}]")
            lines.append(" ".join(row))
        return "\n".join(lines)


def _placement_skeletons(tile: Tile) -> Tuple[PlacementSkeleton, ...]:
    key = (
        tile.tile_id,
        int(tile.left.terrain),
        int(tile.right.terrain),
        tile.left.crowns,
        tile.right.crowns,
    )
    cached = _PLACEMENT_SKELETON_CACHE.get(key)
    if cached is not None:
        return cached

    skeletons: List[PlacementSkeleton] = []
    for r, (swap, dx, dy) in enumerate(ROTATION_DATA):
        h0 = tile.right if swap else tile.left
        h1 = tile.left if swap else tile.right
        skeletons.append((
            r,
            dx,
            dy,
            int(h0.terrain),
            int(h1.terrain),
            h0.crowns,
            h1.crowns,
        ))
    cached = tuple(skeletons)
    _PLACEMENT_SKELETON_CACHE[key] = cached
    return cached


def _coordinate_variants(x: int, y: int) -> Tuple[Tuple[int, int], ...]:
    return (
        (x, y), (-x, y), (x, -y), (-x, -y),
        (y, x), (-y, x), (y, -x), (-y, -x),
    )


def _insert_top_placement(
    top: List[Tuple[float, int, int, int]],
    item: Tuple[float, int, int, int],
) -> None:
    if len(top) < _ROLLOUT_TOP_K:
        top.append(item)
        top.sort(reverse=True)
    elif item[0] > top[-1][0]:
        top[-1] = item
        top.sort(reverse=True)
