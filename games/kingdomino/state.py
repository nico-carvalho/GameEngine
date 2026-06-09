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
from typing import Any, Dict, List, Optional, Tuple

from games.kingdomino.board import Board
from games.kingdomino.scoring import calculate_score
from games.kingdomino.tiles import Tile, make_all_tiles

# Player-count rules
TILES_TO_REMOVE = {2: 24, 3: 12, 4: 0}
DRAFT_SIZE = {2: 4, 3: 3, 4: 4}
KINGS_PER_PLAYER = {2: 2, 3: 1, 4: 1}

Move = Tuple[Any, ...]
UndoToken = Dict[str, Any]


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
        self.selected_by: Optional[int] = None  # player_id or None

    @property
    def available(self) -> bool:
        return self.selected_by is None


class KingdominoState:
    """Complete mutable state for a Kingdomino game."""

    def __init__(
        self,
        num_players: int = 2,
        seed: Optional[int] = None,
        board_size: int = 5,
    ) -> None:
        if num_players < 2 or num_players > 4:
            raise ValueError("Kingdomino supports 2-4 players")

        self.num_players = num_players
        self.kings_per_player = KINGS_PER_PLAYER[num_players]
        self.draft_size = DRAFT_SIZE[num_players]

        self.players: List[PlayerData] = [
            PlayerData(i, f"Player {i}", board_size)
            for i in range(num_players)
        ]

        rng = random.Random(seed)
        tiles = make_all_tiles()
        rng.shuffle(tiles)
        remove = TILES_TO_REMOVE[num_players]
        self.tile_stack: List[Tile] = tiles[remove:]

        self.phase = Phase.DRAFT
        self.turn: int = 0
        self.winner: Optional[int] = None

        # Draft state
        self.draft_slots: List[DraftSlot] = []
        self.pick_order: List[int] = []  # player_ids in order
        self.pick_idx: int = 0

        # Placement state
        self.placement_queue: List[Tuple[int, Tile]] = []  # (player_id, tile)
        self.placement_idx: int = 0

        # Previous draft for pick-order calculation
        self._prev_draft_order: Optional[List[Tuple[int, int]]] = None  # (tile_id, player_id)

        # Drawing tiles state (chance nodes)
        self._drawn_tiles: List[Tile] = []
        self._tiles_needed: int = 0

        self._start_draft(rng)

    # ------------------------------------------------------------------
    # Draft management
    # ------------------------------------------------------------------

    def _start_draft(self, rng: Optional[random.Random] = None) -> bool:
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

            base = list(range(self.num_players))
            rng.shuffle(base)
            order = []
            for _ in range(self.kings_per_player):
                order.extend(base)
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
        self.phase = Phase.DRAFT

    def _finish_draft(self) -> None:
        self._prev_draft_order = [
            (slot.tile.tile_id, slot.selected_by)
            for slot in self.draft_slots
            if slot.selected_by is not None
        ]
        queue = sorted(self._prev_draft_order, key=lambda x: x[0])
        self.placement_queue = [
            (pid, self._find_tile(tid))
            for tid, pid in queue
        ]
        self.placement_idx = 0
        self.phase = Phase.PLACEMENT

    def _find_tile(self, tile_id: int) -> Tile:
        for slot in self.draft_slots:
            if slot.tile.tile_id == tile_id:
                return slot.tile
        raise ValueError(f"Tile {tile_id} not found in draft")

    def _advance_placement(self) -> None:
        self.placement_idx += 1
        if self.placement_idx >= len(self.placement_queue):
            self._start_draft()

    def _determine_winner(self) -> None:
        scores = self.get_scores()
        best_id = 0
        best_score = -1
        best_crowns = -1
        for pid, data in scores.items():
            total = data["total"]
            crowns = sum(d[2] for d in data["domains"])
            if total > best_score or (total == best_score and crowns > best_crowns):
                best_score = total
                best_crowns = crowns
                best_id = pid
        self.winner = best_id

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

    def legal_moves(self) -> List[Move]:
        if self.phase == Phase.DRAWING_TILES:
            return []

        moves: List[Move] = []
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

    def apply_move(self, move: Move) -> UndoToken:
        kind = move[0]

        if kind == "DRAW_TILE":
            return self._apply_draw_tile(move[1])

        if kind == "SELECT":
            slot_idx = move[1]
            pid = self.current_player_id()
            undo: UndoToken = {
                "type": "SELECT",
                "player_id": pid,
                "slot_idx": slot_idx,
                "old_pick_idx": self.pick_idx,
                "old_phase": self.phase,
                "old_turn": self.turn,
                "draft_complete": False,
            }
            self.draft_slots[slot_idx].selected_by = pid
            self.pick_idx += 1

            if all(not s.available for s in self.draft_slots):
                self._finish_draft()
                undo["draft_complete"] = True

            self.turn += 1
            return undo

        elif kind == "PLACE":
            _, x, y, rotation = move
            pid = self.current_player_id()
            _, tile = self.placement_queue[self.placement_idx]
            board = self.players[pid].board

            undo = {
                "type": "PLACE",
                "player_id": pid,
                "x": x, "y": y, "rotation": rotation,
                "tile_id": tile.tile_id,
                "old_placement_idx": self.placement_idx,
                "old_phase": self.phase,
                "old_turn": self.turn,
                "old_bounds": (board.min_x, board.max_x, board.min_y, board.max_y),
                "old_tile_stack": None,
                "old_draft_slots": None,
                "old_pick_order": None,
                "old_pick_idx": None,
                "old_prev_draft_order": None,
                "old_winner": self.winner,
                "old_tiles_needed": self._tiles_needed,
                "old_drawn_tiles": list(self._drawn_tiles),
            }

            rt = tile.at_rotation(rotation)
            positions = [(px, py) for px, py, _ in rt.get_positions(x, y)]
            undo["positions"] = positions

            board.place_tile(rt, x, y)
            old_phase = self.phase
            self._advance_placement()

            if self.phase != old_phase:
                undo["old_tile_stack"] = list(self.tile_stack) if self.phase != Phase.GAME_OVER else None
                undo["phase_changed"] = True
                undo["new_phase"] = self.phase
            else:
                undo["phase_changed"] = False

            self.turn += 1
            return undo

        else:  # DISCARD
            pid = self.current_player_id()
            _, tile = self.placement_queue[self.placement_idx]
            board = self.players[pid].board

            undo = {
                "type": "DISCARD",
                "player_id": pid,
                "tile_id": tile.tile_id,
                "old_placement_idx": self.placement_idx,
                "old_phase": self.phase,
                "old_turn": self.turn,
                "old_discarded": list(board.discarded_tiles),
                "old_winner": self.winner,
                "phase_changed": False,
                "old_tiles_needed": self._tiles_needed,
                "old_drawn_tiles": list(self._drawn_tiles),
            }

            board.discard_tile(tile)
            old_phase = self.phase
            self._advance_placement()

            if self.phase != old_phase:
                undo["phase_changed"] = True
                undo["new_phase"] = self.phase

            self.turn += 1
            return undo

    def _apply_draw_tile(self, tile: Tile) -> UndoToken:
        undo: UndoToken = {
            "type": "DRAW_TILE",
            "tile": tile,
            "old_phase": self.phase,
            "old_tiles_needed": self._tiles_needed,
            "old_drawn_count": len(self._drawn_tiles),
        }

        self.tile_stack.remove(tile)
        self._drawn_tiles.append(tile)

        if len(self._drawn_tiles) >= self._tiles_needed:
            undo["old_draft_slots_data"] = [
                (s.tile, s.selected_by) for s in self.draft_slots
            ]
            undo["old_pick_order"] = list(self.pick_order)
            undo["old_pick_idx"] = self.pick_idx
            undo["old_prev_draft_order"] = (
                list(self._prev_draft_order)
                if self._prev_draft_order is not None else None
            )
            self._finish_tile_drawing()
            undo["drawing_finished"] = True
        else:
            undo["drawing_finished"] = False

        return undo

    def undo_move(self, undo: UndoToken) -> None:
        kind = undo["type"]

        if kind == "DRAW_TILE":
            tile = undo["tile"]
            if undo["drawing_finished"]:
                self._drawn_tiles = [slot.tile for slot in self.draft_slots]
                self._drawn_tiles.remove(tile)

                self.draft_slots = []
                for t_data, sel in undo["old_draft_slots_data"]:
                    slot = DraftSlot(t_data)
                    slot.selected_by = sel
                    self.draft_slots.append(slot)
                self.pick_order = undo["old_pick_order"]
                self.pick_idx = undo["old_pick_idx"]
                self._prev_draft_order = undo["old_prev_draft_order"]
            else:
                self._drawn_tiles.remove(tile)

            self.tile_stack.append(tile)
            self._tiles_needed = undo["old_tiles_needed"]
            self.phase = undo["old_phase"]
            return

        if kind == "SELECT":
            self.pick_idx = undo["old_pick_idx"]
            self.phase = undo["old_phase"]
            self.turn = undo["old_turn"]
            self.draft_slots[undo["slot_idx"]].selected_by = None
            if undo["draft_complete"]:
                self.placement_queue = []
                self.placement_idx = 0

        elif kind == "PLACE":
            pid = undo["player_id"]
            board = self.players[pid].board
            board.remove_positions(undo["positions"])
            bounds = undo["old_bounds"]
            board.min_x, board.max_x, board.min_y, board.max_y = bounds

            self.placement_idx = undo["old_placement_idx"]
            self.phase = undo["old_phase"]
            self.turn = undo["old_turn"]
            self.winner = undo["old_winner"]
            self._tiles_needed = undo["old_tiles_needed"]
            self._drawn_tiles = undo["old_drawn_tiles"]

            if undo.get("phase_changed") and undo.get("old_tile_stack") is not None:
                self.tile_stack = undo["old_tile_stack"]

        elif kind == "DISCARD":
            pid = undo["player_id"]
            self.players[pid].board.discarded_tiles = undo["old_discarded"]
            self.placement_idx = undo["old_placement_idx"]
            self.phase = undo["old_phase"]
            self.turn = undo["old_turn"]
            self.winner = undo["old_winner"]
            self._tiles_needed = undo["old_tiles_needed"]
            self._drawn_tiles = undo["old_drawn_tiles"]

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def is_over(self) -> bool:
        return self.phase == Phase.GAME_OVER

    def get_scores(self) -> Dict[int, Dict]:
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
            list(self._prev_draft_order)
            if self._prev_draft_order is not None else None
        )
        s._drawn_tiles = list(self._drawn_tiles)
        s._tiles_needed = self._tiles_needed
        return s
