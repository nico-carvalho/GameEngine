"""Belief model for Odin.

Odin has multiple hidden hands. The base determinization already
resamples those hands and the deal deck from public information. This
model adds a small plausibility weight for worlds where the sampled
current player has practical plays against the public table. This only
affects a non-acting observer. Search at the acting root is uniform.
"""

from __future__ import annotations

import math

from engine.belief import BeliefModel
from games.odin.cards import is_uniform, valid_plays
from games.odin.state import OdinState, Phase


class OdinBeliefModel(BeliefModel[OdinState]):
    """Weighted belief over hidden hands and the deal deck."""

    def weight(self, world: OdinState) -> float:
        if world.phase != Phase.PLAY_OR_PASS:
            return 1.0

        viewer = self.player_id
        current = self.state.current_player
        if current == viewer:
            return 1.0

        hand = world.hands[current]
        if not hand:
            return 1.0

        table_count = len(self.state.table)
        table_value = self.state.table_value
        play_count = len(valid_plays(hand, table_count, table_value))
        uniform_bonus = 0.5 if is_uniform(hand) else 0.0
        pressure = math.log1p(play_count) * 0.15 + uniform_bonus
        return min(3.0, 1.0 + pressure)
