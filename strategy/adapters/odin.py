from __future__ import annotations

from typing import Any

from engine.game import Game
from games.odin.cards import combined_value, is_uniform
from strategy.adapters.base import StrategyGameAdapter
from strategy.types import FeatureVisibility


class OdinStrategyAdapter(StrategyGameAdapter):
    game_key = "odin"

    def state_features(self, game: Game, state: Any, actor: int) -> dict[str, Any]:
        hand = state.hands[actor]
        return {
            "turn": state.turn,
            "round": state.round_num,
            "seat": actor,
            "player_count": state.num_players,
            "phase": state.phase.value,
            "own_hand_size": len(hand),
            "own_uniform": is_uniform(hand) if hand else True,
            "table_count": len(state.table),
            "table_value": state.table_value,
            "score": state.scores[actor],
            "is_trick_leader": state.last_player == actor,
        }

    def action_features(self, game: Game, state: Any, actor: int, action: Any) -> dict[str, Any]:
        kind = str(action[0])
        if kind == "PLAY":
            cards = list(action[1])
            value = combined_value(cards)
            count = len(cards)
            if count >= max(2, len(state.hands[actor]) // 2):
                family = "large_shed_attack"
            elif value > state.table_value + 4:
                family = "high_combination_attack"
            else:
                family = "small_combination_development"
            remaining = list(state.hands[actor])
            for card in cards:
                remaining.remove(card)
            return {
                "family": family,
                "cards_shed": count,
                "combined_value": value,
                "mean_card_value": sum(card[0] for card in cards) / count,
                "relative_raise": value - state.table_value,
                "opening_play": len(state.table) == 0,
                "hand_size_after": len(remaining),
                "hand_uniform_after": is_uniform(remaining) if remaining else True,
                "uniform_by": (
                    "value"
                    if remaining and len({card[0] for card in remaining}) == 1
                    else "color"
                    if remaining and len({card[1] for card in remaining}) == 1
                    else "none"
                ),
                "map_bin": f"play:{count}:{min(value // 5, 5)}",
            }
        if kind == "KEEP":
            card = action[1]
            return {
                "family": "resource_preservation",
                "kept_value": card[0],
                "kept_color": card[1],
                "map_bin": f"keep:{card[0]}",
            }
        return {"family": "wait_pass", "map_bin": "pass"}

    def feature_visibility(self) -> dict[str, FeatureVisibility]:
        return {
            "own_hand_size": FeatureVisibility.ACTOR_PRIVATE,
            "own_uniform": FeatureVisibility.ACTOR_PRIVATE,
        }
