"""
Kingdomino view adapter.

Produces a JSON payload describing:

* all player boards (grid of placed half-tiles with terrain + crowns),
* the current draft row (tile ids + which seat selected each slot),
* the placement queue + currently-active tile,
* live scores and overall game phase.

The action schema differentiates ``SELECT`` (draft), ``PLACE``
(placement with rotation), and ``DISCARD`` (when no valid placement).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from engine.game import Game
from games.kingdomino.board import PlacedHalf
from games.kingdomino.state import KingdominoState, Phase
from games.kingdomino.tiles import TERRAIN_NAMES, Tile, TileHalf
from interface.view_adapter import GameViewAdapter


def _half_json(half: TileHalf) -> Dict[str, Any]:
    return {
        "terrain": TERRAIN_NAMES[half.terrain],
        "crowns": half.crowns,
    }


def _tile_json(tile: Tile) -> Dict[str, Any]:
    return {
        "tile_id": tile.tile_id,
        "left": _half_json(tile.left),
        "right": _half_json(tile.right),
    }


def _placed_json(cell: PlacedHalf) -> Dict[str, Any]:
    return {
        "tile_id": cell.tile_id,
        "terrain": TERRAIN_NAMES[cell.half.terrain],
        "crowns": cell.half.crowns,
    }


class KingdominoView(GameViewAdapter):
    """View adapter for Kingdomino."""

    game_type = "kingdomino"

    def render_data(
        self,
        game: Game,
        state: KingdominoState,
        viewer_pid: int,
    ) -> Dict[str, Any]:
        scores = state.get_scores()

        boards: Dict[str, Any] = {}
        for p in state.players:
            board = p.board
            cells = {
                f"{x},{y}": _placed_json(cell)
                for (x, y), cell in board.grid.items()
            }
            boards[str(p.player_id)] = {
                "player_id": p.player_id,
                "name": p.name,
                "grid": cells,
                "bounds": {
                    "min_x": board.min_x,
                    "max_x": board.max_x,
                    "min_y": board.min_y,
                    "max_y": board.max_y,
                    "size": board.size,
                },
                "discarded": list(board.discarded_tiles),
                "score": scores[p.player_id]["total"],
                "score_breakdown": {
                    "domains": [
                        {
                            "terrain": TERRAIN_NAMES[d[0]],
                            "size": d[1],
                            "crowns": d[2],
                            "value": d[1] * d[2],
                        }
                        for d in scores[p.player_id]["domains"]
                    ],
                    "empire_du_milieu": scores[p.player_id]["empire_du_milieu"],
                    "harmonie": scores[p.player_id]["harmonie"],
                },
            }

        draft = []
        for i, slot in enumerate(state.draft_slots):
            draft.append(
                {
                    "index": i,
                    "tile": _tile_json(slot.tile),
                    "selected_by": slot.selected_by,
                }
            )

        placement_queue = []
        for pid, tile in state.placement_queue:
            placement_queue.append(
                {"player_id": pid, "tile": _tile_json(tile)}
            )

        current_tile: Optional[Dict[str, Any]] = None
        valid_placements: List[Dict[str, Any]] = []
        if state.phase == Phase.PLACEMENT and state.placement_queue:
            pid, tile = state.placement_queue[state.placement_idx]
            current_tile = {
                "player_id": pid,
                "tile": _tile_json(tile),
            }
            board = state.players[pid].board
            for x, y, r in board.valid_placements(tile):
                valid_placements.append({"x": x, "y": y, "rotation": r})

        return {
            "type": self.game_type,
            "turn": state.turn,
            "phase": state.phase.value,
            "current_player": state.current_player_id(),
            "viewer_pid": viewer_pid,
            "num_players": state.num_players,
            "draft_size": state.draft_size,
            "tile_stack_size": len(state.tile_stack),
            "boards": boards,
            "draft": draft,
            "placement_queue": placement_queue,
            "placement_idx": state.placement_idx,
            "current_tile": current_tile,
            "valid_placements": valid_placements,
            "scores": {pid: s["total"] for pid, s in scores.items()},
            "winner": state.winner,
            "is_game_over": state.phase == Phase.GAME_OVER,
        }

    def action_schema(
        self, game: Game, state: KingdominoState
    ) -> Dict[str, Any]:
        if state.phase == Phase.DRAFT:
            return {
                "type": "select_draft_slot",
                "num_slots": len(state.draft_slots),
                "available": [
                    i for i, s in enumerate(state.draft_slots) if s.available
                ],
            }
        if state.phase == Phase.PLACEMENT:
            return {"type": "place_tile"}
        if state.phase == Phase.DRAWING_TILES:
            return {"type": "chance"}
        return {"type": "none"}

    def encode_action(
        self, state: KingdominoState, raw_action: Dict[str, Any]
    ) -> Any:
        kind = raw_action.get("kind")
        if kind == "SELECT":
            try:
                slot_idx = int(raw_action["slot_idx"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "SELECT requires integer 'slot_idx'"
                ) from exc
            return ("SELECT", slot_idx)
        if kind == "PLACE":
            try:
                x = int(raw_action["x"])
                y = int(raw_action["y"])
                r = int(raw_action["rotation"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "PLACE requires integer 'x', 'y', and 'rotation'"
                ) from exc
            return ("PLACE", x, y, r)
        if kind == "DISCARD":
            return ("DISCARD",)
        raise ValueError(f"Unknown Kingdomino action kind: {kind!r}")

    def legal_actions_payload(
        self, game: Game, state: KingdominoState
    ) -> List[Dict[str, Any]]:
        payload: List[Dict[str, Any]] = []
        for a in game.legal_actions(state):
            if a[0] == "SELECT":
                payload.append(
                    {
                        "raw": {"kind": "SELECT", "slot_idx": a[1]},
                        "label": f"Select draft slot {a[1]}",
                    }
                )
            elif a[0] == "PLACE":
                _, x, y, r = a
                payload.append(
                    {
                        "raw": {
                            "kind": "PLACE",
                            "x": x,
                            "y": y,
                            "rotation": r,
                        },
                        "label": f"Place at ({x},{y}) r{r}",
                    }
                )
            elif a[0] == "DISCARD":
                payload.append(
                    {
                        "raw": {"kind": "DISCARD"},
                        "label": "Discard tile",
                    }
                )
        return payload

    def describe_action(self, game: Game, action: Any) -> str:
        if not isinstance(action, tuple) or not action:
            return str(action)
        kind = action[0]
        if kind == "SELECT":
            return f"Select draft slot {action[1]}"
        if kind == "PLACE":
            _, x, y, r = action
            return f"Place tile at ({x}, {y}) rot {r}"
        if kind == "DISCARD":
            return "Discard tile"
        if kind == "DRAW_TILE":
            tile = action[1]
            return f"Draw tile #{tile.tile_id}"
        return str(action)
