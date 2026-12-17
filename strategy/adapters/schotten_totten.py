from __future__ import annotations

from typing import Any

from engine.game import Game
from strategy.adapters.base import StrategyGameAdapter
from strategy.types import FeatureVisibility


class SchottenTottenStrategyAdapter(StrategyGameAdapter):
    game_key = "schotten_totten"

    def opening_labels(self, map_bin: str, family: str, features: dict[str, Any]) -> list[str]:
        labels = super().opening_labels(map_bin, family, features)
        formation = features.get("formation_target")
        if formation is not None:
            labels.append(f"formation:{formation}")
        return labels

    def state_features(self, game: Game, state: Any, actor: int) -> dict[str, Any]:
        opp = 1 - actor
        claimed = [0, 0]
        for frontier in state.frontiers:
            if frontier.claimed_by is not None:
                claimed[frontier.claimed_by] += 1
        values = [card.value for card in state.hands[actor]]
        colors = len({card.color for card in state.hands[actor]})
        return {
            "turn": state.turn,
            "seat": actor,
            "deck_remaining": len(state.deck),
            "own_claimed": claimed[actor],
            "opponent_claimed": claimed[opp],
            "own_hand_size": len(state.hands[actor]),
            "own_hand_mean_value": sum(values) / len(values) if values else 0.0,
            "own_hand_color_diversity": colors,
        }

    def action_features(self, game: Game, state: Any, actor: int, action: Any) -> dict[str, Any]:
        kind = str(action[0])
        if kind == "PLAY":
            _, card_index, frontier_index = action
            card = state.hands[actor][card_index]
            canonical_frontier = min(frontier_index, 8 - frontier_index)
            opponent_cards = len(state.frontiers[frontier_index].sides[1 - actor].cards)
            own_cards = list(state.frontiers[frontier_index].sides[actor].cards) + [card]
            values = sorted(item.value for item in own_cards)
            colors = {item.color for item in own_cards}
            same_value = len(set(values)) == 1
            straight_possible = len(set(values)) == len(values) and values[-1] - values[0] <= 2
            if same_value:
                formation = "three_of_a_kind"
            elif len(colors) == 1 and straight_possible:
                formation = "straight_flush"
            elif len(colors) == 1:
                formation = "flush"
            elif straight_possible:
                formation = "straight"
            else:
                formation = "high_card"
            adjacent_pressure = sum(
                len(state.frontiers[index].sides[1 - actor].cards)
                for index in (frontier_index - 1, frontier_index + 1)
                if 0 <= index < len(state.frontiers)
            )
            family = "defense" if opponent_cards >= 2 else "formation_attack"
            return {
                "family": family,
                "frontier": frontier_index,
                "canonical_frontier": canonical_frontier,
                "card_value": card.value,
                "card_color": card.color,
                "opponent_cards_here": opponent_cards,
                "formation_target": formation,
                "own_cards_after": len(own_cards),
                "adjacent_opponent_pressure": adjacent_pressure,
                "contests_frontier": opponent_cards > 0,
                "map_bin": f"frontier:{canonical_frontier}",
            }
        if kind == "CLAIM":
            frontier = int(action[1])
            return {
                "family": "claim",
                "frontier": frontier,
                "map_bin": f"frontier:{min(frontier, 8 - frontier)}",
            }
        return {"family": "claim_pass", "map_bin": "claim_pass"}

    def feature_visibility(self) -> dict[str, FeatureVisibility]:
        return {
            "own_hand_size": FeatureVisibility.ACTOR_PRIVATE,
            "own_hand_mean_value": FeatureVisibility.ACTOR_PRIVATE,
            "own_hand_color_diversity": FeatureVisibility.ACTOR_PRIVATE,
        }
