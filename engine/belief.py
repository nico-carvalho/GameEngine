"""Belief models for imperfect-information search.

A belief model samples fully-specified worlds that are consistent with
one player's observation. The default model delegates to
``Game.sample_determinization`` and assigns every world equal weight.
Game-specific models can bias sampled worlds without exposing the true
hidden state to the search agent.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Generic

from engine.game.base import Game
from engine.game.types import State


@dataclass(frozen=True)
class BeliefSample(Generic[State]):
    """One sampled world plus its non-negative range weight."""

    state: State
    weight: float = 1.0


class BeliefModel(Generic[State]):
    """Uniform belief model backed by ``sample_determinization``."""

    def __init__(self, game: Game[State, Any], state: State, player_id: int) -> None:
        self.game = game
        self.state = state
        self.player_id = player_id

    def sample(self, rng: random.Random | None = None) -> State:
        """Return one determinized world."""
        return self.game.sample_determinization(self.state, self.player_id, rng)

    def weight(self, world: State) -> float:
        """Return this world's relative plausibility.

        The base model is uniform. Overrides should use only public
        state plus the sampled world's hypothesized hidden fields, never
        the original state's true hidden fields.
        """
        return 1.0

    def sample_weighted(
        self,
        rng: random.Random | None = None,
    ) -> BeliefSample[State]:
        """Sample a world and attach a sanitized non-negative weight."""
        world = self.sample(rng)
        weight = self.weight(world)
        if not math.isfinite(weight) or weight < 0.0:
            weight = 0.0
        return BeliefSample(state=world, weight=weight)

    def samples(
        self,
        count: int,
        rng: random.Random | None = None,
    ) -> Iterator[BeliefSample[State]]:
        """Yield ``count`` weighted samples."""
        for _ in range(count):
            yield self.sample_weighted(rng)


UniformBeliefModel = BeliefModel
