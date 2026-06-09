"""Belief model for Schotten Totten.

The sampler itself stays grounded in ``SchottenTottenState.determinize``:
opponent hand and deck are resampled from the public unrevealed pool.
The range weight is intentionally lightweight and uses only public board
pressure plus the sampled world's hypothesized opponent hand.
"""

from __future__ import annotations

from engine.belief import BeliefModel
from games.schotten_totten.state import SchottenTottenState


class SchottenTottenBeliefModel(BeliefModel[SchottenTottenState]):
    """Weighted belief over opponent hand / deck determinizations."""

    def weight(self, world: SchottenTottenState) -> float:
        viewer = self.player_id
        opponent = 1 - viewer
        opponent_hand = world.hands[opponent]
        if not opponent_hand:
            return 1.0

        pressure = 0.0
        open_frontiers = 0
        for frontier in self.state.frontiers:
            if frontier.claimed_by is not None:
                continue
            open_frontiers += 1
            opp_cards = frontier.sides[opponent].cards
            my_cards = frontier.sides[viewer].cards
            if not opp_cards or len(opp_cards) >= 3:
                continue

            deficit = max(0, len(my_cards) - len(opp_cards))
            for card in opponent_hand:
                same_color = any(card.color == c.color for c in opp_cards)
                near_value = any(abs(card.value - c.value) <= 1 for c in opp_cards)
                high_card = card.value >= 7
                if same_color and near_value:
                    pressure += 0.30
                elif same_color or near_value:
                    pressure += 0.12
                if deficit and high_card:
                    pressure += 0.04 * deficit

        if open_frontiers == 0:
            return 1.0
        return min(4.0, 1.0 + pressure / open_frontiers)

