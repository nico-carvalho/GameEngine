"""Random agent: selects a uniformly random legal action."""

from __future__ import annotations

import random
from typing import Any

from agents.base import Agent
from engine.action_policy import ActionPolicyMode, select_actions
from engine.game import Game


class RandomAgent(Agent):
    """Selects a uniformly random action from legal moves."""

    def __init__(
        self,
        seed: int | None = None,
        label: str | None = None,
        *,
        action_policy_mode: str = ActionPolicyMode.RULES,
    ) -> None:
        super().__init__(label=label or "Random")
        self._rng = random.Random(seed)
        self.action_policy_mode = action_policy_mode

    def select_action(self, game: Game, state: Any) -> Any:
        selection = select_actions(game, state, mode=self.action_policy_mode)
        if not selection.actions:
            return None
        return self._rng.choice(selection.actions)
