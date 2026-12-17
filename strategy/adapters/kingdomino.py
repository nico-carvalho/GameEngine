from __future__ import annotations

from typing import Any

from engine.game import Game
from games.kingdomino.scoring import calculate_score
from strategy.adapters.base import StrategyGameAdapter


class KingdominoStrategyAdapter(StrategyGameAdapter):
    game_key = "kingdomino"

    def plain_label(self, treatment: str, player_count: int) -> str:
        if treatment.startswith("draft_rank:"):
            rank = int(treatment.split(":", 1)[1])
            draft_size = {2: 4, 3: 3, 4: 4}.get(player_count, player_count)
            return f"draft slot {rank} of {draft_size} (0 = lowest-numbered available domino)"
        return treatment.replace("_", " ")

    def state_features(self, game: Game, state: Any, actor: int) -> dict[str, Any]:
        score = calculate_score(state.players[actor].board)
        crowns = sum(domain[2] for domain in score["domains"])
        return {
            "turn": state.turn,
            "seat": actor,
            "player_count": state.num_players,
            "phase": state.phase.value,
            "score": score["total"],
            "domain_score": score["domain_total"],
            "crowns": crowns,
            "castle_centered": state.players[actor].board.is_castle_centered,
            "board_complete": state.players[actor].board.is_complete,
            "draft_position": state.pick_idx if state.phase.value == "draft" else None,
        }

    def action_features(self, game: Game, state: Any, actor: int, action: Any) -> dict[str, Any]:
        kind = str(action[0])
        if kind == "SELECT":
            slot = state.draft_slots[int(action[1])]
            tile = slot.tile
            crowns = tile.total_crowns()
            family = "crown_draft" if crowns else "terrain_draft"
            return {
                "family": family,
                "slot": int(action[1]),
                "tile_id": tile.tile_id,
                "crowns": crowns,
                "draft_rank": int(action[1]),
                "future_priority_cost": tile.tile_id,
                "crown_density": crowns / 2.0,
                "terrain_left": int(tile.left.terrain),
                "terrain_right": int(tile.right.terrain),
                "map_bin": f"draft_rank:{int(action[1])}",
            }
        if kind == "PLACE":
            _, x, y, rotation = action
            distance = abs(x) + abs(y)
            board = state.players[actor].board
            _pid, tile = state.placement_queue[state.placement_idx]
            before = calculate_score(board)
            post = game.clone_state(state)
            game.apply_action(post, action)
            after_board = post.players[actor].board
            after = calculate_score(after_board)
            family = "center_placement" if distance <= 2 else "domain_expansion"
            return {
                "family": family,
                "x": x,
                "y": y,
                "rotation": rotation,
                "castle_distance": distance,
                "placement_quality": board.placement_quality(tile, x, y, rotation),
                "score_delta": after["total"] - before["total"],
                "domain_score_delta": after["domain_total"] - before["domain_total"],
                "crowns_on_tile": tile.total_crowns(),
                "castle_centered_after": after_board.is_castle_centered,
                "board_complete_after": after_board.is_complete,
                "map_bin": f"placement:{x},{y}",
            }
        return {"family": "discard", "map_bin": "discard"}
