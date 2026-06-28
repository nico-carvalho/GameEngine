"""Cheap rollout policy for Klondike solitaire."""

from __future__ import annotations

import random
from typing import Any

from engine.game import Game
from games.solitaire.game import solitaire_rollout_priority_actions
from games.solitaire.state import SolitaireState


def heuristic_rollout_policy(
    game: Game,
    state: SolitaireState,
    rng: random.Random,
) -> Any:
    actions = solitaire_rollout_priority_actions(state)
    if not actions:
        return None
    return rng.choice(actions)
