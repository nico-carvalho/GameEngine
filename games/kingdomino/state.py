"""
Game state for Kingdomino.

Manages the complete game flow: draft selection, tile placement, round
transitions, and winner determination. Supports in-place apply/undo.

Chance model:
    When a new draft round starts (after all placements), the state enters
    DRAWING_TILES phase. Each tile drawn from the stack is an explicit
    chance node — Nature picks a tile with uniform probability from the
    remaining stack. After draft_size tiles are drawn, they are sorted
    by tile_id and the state transitions to DRAFT phase.
    The initial draft at game start is pre-resolved (seeded).
"""

from __future__ import annotations

import random
from enum import Enum
from typing import Any

from games.kingdomino.board import Board
from games.kingdomino.scoring import ScoreBreakdown, calculate_score, kingdomino_winners
from games.kingdomino.tiles import Tile, make_all_tiles

# Player-count rules
TILES_TO_REMOVE = {2: 24, 3: 12, 4: 0}
DRAFT_SIZE = {2: 4, 3: 3, 4: 4}
KINGS_PER_PLAYER = {2: 2, 3: 1, 4: 1}

Move = tuple[Any, ...]
UndoToken = dict[str, Any]


class Phase(Enum):
    DRAFT = "draft"
    PLACEMENT = "placement"
    DRAWING_TILES = "drawing_tiles"
    GAME_OVER = "game_over"


class PlayerData:
    """Per-player data (board + metadata)."""

    __slots__ = ("player_id", "name", "board")

    def __init__(self, player_id: int, name: str, board_size: int = 5) -> None:
        self.player_id = player_id
        self.name = name
        self.board = Board(size=board_size)


class DraftSlot:
    __slots__ = ("tile", "selected_by")

    def __init__(self, tile: Tile) -> None:
        self.tile = tile
        self.selected_by: int | None = None  # player_id or None

    @property
    def available(self) -> bool:
        return self.selected_by is None


class KingdominoState:
    """Complete mutable state for a Kingdomino game."""

    def __init__(
        self,
        num_players: int = 2,
        seed: int | None = None,
        board_size: int = 5,
    ) -> None:
        if num_players < 2 or num_players > 4:
            raise ValueError("Kingdomino supports 2-4 players")
        if board_size not in (5, 7) or (board_size == 7 and num_players != 2):
            raise ValueError("Kingdomino supports 5x5, or 7x7 Mighty Duel with two players")

        self.num_players = num_players
        self.kings_per_player = KINGS_PER_PLAYER[num_players]
        self.draft_size = DRAFT_SIZE[num_players]

        self.players: list[PlayerData] = [
            PlayerData(i, f"Player {i}", board_size) for i in range(num_players)
        ]

        rng = random.Random(seed)
        tiles = make_all_tiles()
        rng.shuffle(tiles)
        remove = 0 if board_size == 7 else TILES_TO_REMOVE[num_players]
        self.tile_stack: list[Tile] = tiles[remove:]

        self.phase = Phase.DRAFT
        self.turn: int = 0
        self.winner: int | None = None

        # Draft state
        self.draft_slots: list[DraftSlot] = []
        self.pick_order: list[int] = []  # player_ids in order
        self.pick_idx: int = 0

        # Placement state
        self.placement_queue: list[tuple[int, Tile]] = []  # (player_id, tile)
        self.placement_idx: int = 0

        # Previous draft for pick-order calculation
        self._prev_draft_order: list[tuple[int, int]] | None = None  # (tile_id, player_id)

        # Drawing tiles state (chance nodes)
        self._drawn_tiles: list[Tile] = []
        self._tiles_needed: int = 0

        self._start_draft(rng)

    # ------------------------------------------------------------------
    # Draft management
    # ------------------------------------------------------------------

    def _start_draft(self, rng: random.Random | None = None) -> bool:
        """Start a draft round. For the INITIAL draft (rng provided),
        tiles are drawn immediately. For subsequent drafts (rng=None),
        we enter DRAWING_TILES phase for explicit chance nodes."""
        if not self.tile_stack:
            self.phase = Phase.GAME_OVER
            self._determine_winner()
            return False

        if rng is not None:
            n = min(self.draft_size, len(self.tile_stack))
            drawn = self.tile_stack[:n]
            self.tile_stack = self.tile_stack[n:]
            drawn.sort(key=lambda t: t.tile_id)
            self.draft_slots = [DraftSlot(t) for t in drawn]

            order = [pid for pid in range(self.num_players) for _ in range(self.kings_per_player)]
            rng.shuffle(order)
            self.pick_order = order
            self.pick_idx = 0
            self.phase = Phase.DRAFT
            return True

        self._tiles_needed = min(self.draft_size, len(self.tile_stack))
        self._drawn_tiles = []
        if self._tiles_needed == 0:
            self.phase = Phase.GAME_OVER
            self._determine_winner()
            return False
        self.phase = Phase.DRAWING_TILES
        return True

    def _finish_tile_drawing(self) -> None:
        """All tiles drawn via chance nodes — sort and enter DRAFT."""
        drawn = list(self._drawn_tiles)
        drawn.sort(key=lambda t: t.tile_id)
        self.draft_slots = [DraftSlot(t) for t in drawn]
        self._drawn_tiles = []
        self._tiles_needed = 0

        if self._prev_draft_order is not None:
            order = [pid for _, pid in sorted(self._prev_draft_order)]
            self.pick_order = order
        else:
            order = list(range(self.num_players))
            for _ in range(self.kings_per_player - 1):
                order.extend(list(range(self.num_players)))
            self.pick_order = order

        self.pick_idx = 0
        self.phase = Phase.PLACEMENT if self.placement_queue else Phase.DRAFT

    def _finish_draft(self) -> None:
        self._prev_draft_order = [
            (slot.tile.tile_id, slot.selected_by)
            for slot in self.draft_slots
            if slot.selected_by is not None
        ]
        queue = sorted(self._prev_draft_order, key=lambda x: x[0])
        self.placement_queue = [(pid, self._find_tile(tid)) for tid, pid in queue]
        self.placement_idx = 0
        self.phase = Phase.PLACEMENT
        if self.tile_stack:
            self._start_draft()
        else:
            self.draft_slots = []  # final row: place each remaining domino, without selecting

    def _find_tile(self, tile_id: int) -> Tile:
        for slot in self.draft_slots:
            if slot.tile.tile_id == tile_id:
                return slot.tile
        raise ValueError(f"Tile {tile_id} not found in draft")

    def _advance_placement(self) -> None:
        if any(slot.available for slot in self.draft_slots):
            # The SAME king now selects from the already visible next row.
            self.phase = Phase.DRAFT
        else:
            self.placement_idx += 1
            if self.placement_idx >= len(self.placement_queue):
                self.phase = Phase.GAME_OVER
                self._determine_winner()

    def _determine_winner(self) -> None:
        winners = kingdomino_winners(self.get_scores())
        self.winner = winners[0] if len(winners) == 1 else None

    # ------------------------------------------------------------------
    # Current player
    # ------------------------------------------------------------------

    def current_player_id(self) -> int:
        if self.phase == Phase.DRAFT:
            return self.pick_order[self.pick_idx]
        elif self.phase == Phase.PLACEMENT:
            return self.placement_queue[self.placement_idx][0]
        return 0

    # ------------------------------------------------------------------
    # Legal moves
    # ------------------------------------------------------------------

    def legal_moves(self) -> list[Move]:
        if self.phase == Phase.DRAWING_TILES:
            return []

        moves: list[Move] = []
        if self.phase == Phase.DRAFT:
            for i, slot in enumerate(self.draft_slots):
                if slot.available:
                    moves.append(("SELECT", i))
        elif self.phase == Phase.PLACEMENT:
            pid, tile = self.placement_queue[self.placement_idx]
            board = self.players[pid].board
            placements = board.valid_placements(tile)
            for x, y, r in placements:
                moves.append(("PLACE", x, y, r))
            if not placements:
                moves.append(("DISCARD",))
        return moves

    # ------------------------------------------------------------------
    # Apply / Undo
    # ------------------------------------------------------------------

    def _flow_snapshot(self) -> dict[str, Any]:
        """Small phase metadata only; board mutations keep their own undo data."""
        return {
            "phase": self.phase,
            "turn": self.turn,
            "winner": self.winner,
            "draft_slots": [(slot.tile, slot.selected_by) for slot in self.draft_slots],
            "pick_order": list(self.pick_order),
            "pick_idx": self.pick_idx,
            "placement_queue": list(self.placement_queue),
            "placement_idx": self.placement_idx,
            "_prev_draft_order": self._prev_draft_order,
            "_drawn_tiles": list(self._drawn_tiles),
            "_tiles_needed": self._tiles_needed,
        }

    def apply_move(self, move: Move) -> UndoToken:
        if not self._valid_move_shape_and_placement(move):
            raise ValueError(f"Illegal Kingdomino move: {move}")
        kind = move[0]
        undo: UndoToken = {"type": kind, "flow": self._flow_snapshot()}
        if kind == "DRAW_TILE":
            try:
                index = self.tile_stack.index(move[1])
            except ValueError as exc:
                raise ValueError(f"Illegal Kingdomino move: {move}") from exc
            tile = self.tile_stack.pop(index)
            undo.update(tile=tile, tile_index=index)
            self._drawn_tiles.append(tile)
            if len(self._drawn_tiles) == self._tiles_needed:
                self._finish_tile_drawing()
            return undo

        pid = self.current_player_id()
        if kind == "SELECT":
            self.draft_slots[move[1]].selected_by = pid
            self.pick_idx += 1
            if self.placement_queue:
                self.placement_idx += 1
            if all(not slot.available for slot in self.draft_slots):
                self._finish_draft()
            elif self.placement_queue:
                self.phase = Phase.PLACEMENT
        else:
            board = self.players[pid].board
            tile = self.placement_queue[self.placement_idx][1]
            undo["player_id"] = pid
            if kind == "PLACE":
                _, x, y, rotation = move
                undo["old_bounds"] = (board.min_x, board.max_x, board.min_y, board.max_y)
                rotated = tile.at_rotation(rotation)
                undo["positions"] = [(px, py) for px, py, _ in rotated.get_positions(x, y)]
                board.place_tile(rotated, x, y)
            else:
                undo["old_discarded"] = list(board.discarded_tiles)
                board.discard_tile(tile)
            self._advance_placement()
        self.turn += 1
        return undo

    def _valid_move_shape_and_placement(self, move: Move) -> bool:
        if not isinstance(move, tuple) or not move:
            return False
        kind = move[0]
        if kind == "DRAW_TILE":
            return self.phase == Phase.DRAWING_TILES and len(move) == 2
        if kind == "SELECT":
            return (
                self.phase == Phase.DRAFT
                and len(move) == 2
                and type(move[1]) is int
                and 0 <= move[1] < len(self.draft_slots)
                and self.draft_slots[move[1]].available
            )
        if self.phase != Phase.PLACEMENT or not 0 <= self.placement_idx < len(self.placement_queue):
            return False
        pid, tile = self.placement_queue[self.placement_idx]
        board = self.players[pid].board
        if kind == "PLACE":
            return (
                len(move) == 4
                and all(type(value) is int for value in move[1:])
                and 0 <= move[3] < 4
                and board.can_place(tile.at_rotation(move[3]), move[1], move[2])
            )
        return kind == "DISCARD" and len(move) == 1 and not board.has_valid_placement(tile)

    def undo_move(self, undo: UndoToken) -> None:
        kind = undo["type"]
        if kind == "DRAW_TILE":
            self.tile_stack.insert(undo["tile_index"], undo["tile"])
        elif kind == "PLACE":
            board = self.players[undo["player_id"]].board
            board.remove_positions(undo["positions"])
            board.min_x, board.max_x, board.min_y, board.max_y = undo["old_bounds"]
        elif kind == "DISCARD":
            self.players[undo["player_id"]].board.discarded_tiles = undo["old_discarded"]
        for name, value in undo["flow"].items():
            if name == "draft_slots":
                self.draft_slots = []
                for tile, selected_by in value:
                    slot = DraftSlot(tile)
                    slot.selected_by = selected_by
                    self.draft_slots.append(slot)
            else:
                setattr(self, name, value)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def is_over(self) -> bool:
        return self.phase == Phase.GAME_OVER

    def get_scores(self) -> dict[int, ScoreBreakdown]:
        return {p.player_id: calculate_score(p.board) for p in self.players}

    def copy(self) -> KingdominoState:
        s = KingdominoState.__new__(KingdominoState)
        s.num_players = self.num_players
        s.kings_per_player = self.kings_per_player
        s.draft_size = self.draft_size
        s.players = []
        for p in self.players:
            np = PlayerData.__new__(PlayerData)
            np.player_id = p.player_id
            np.name = p.name
            np.board = p.board.copy()
            s.players.append(np)
        s.tile_stack = list(self.tile_stack)
        s.phase = self.phase
        s.turn = self.turn
        s.winner = self.winner
        s.draft_slots = []
        for sl in self.draft_slots:
            ns = DraftSlot.__new__(DraftSlot)
            ns.tile = sl.tile
            ns.selected_by = sl.selected_by
            s.draft_slots.append(ns)
        s.pick_order = list(self.pick_order)
        s.pick_idx = self.pick_idx
        s.placement_queue = list(self.placement_queue)
        s.placement_idx = self.placement_idx
        s._prev_draft_order = (
            list(self._prev_draft_order) if self._prev_draft_order is not None else None
        )
        s._drawn_tiles = list(self._drawn_tiles)
        s._tiles_needed = self._tiles_needed
        return s
