"""Random agent: selects a uniformly random legal action."""

from __future__ import annotations

import random
from typing import Any, Optional

from agents.base import Agent
from engine.game import Game


class RandomAgent(Agent):
    """Selects a uniformly random action from legal moves."""

    def __init__(self, seed: Optional[int] = None, label: Optional[str] = None) -> None:
        super().__init__(label=label or "Random")
        self._rng = random.Random(seed)

    def select_action(self, game: Game, state: Any) -> Any:
        actions = game.legal_actions(state)
        if not actions:
            return None
        return self._rng.choice(actions)
