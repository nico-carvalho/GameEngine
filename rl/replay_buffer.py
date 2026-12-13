"""
Experience replay buffer for reinforcement learning.

Stores (state, action, reward, next_state, done) transitions collected
during self-play for off-policy training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rl.learn.common.replay import ReplayBuffer as UniformReplayBuffer

DEFAULT_READY_SIZE = 64


@dataclass
class Transition:
    """A single experience transition."""

    state: Any
    action: Any
    reward: float
    next_state: Any
    done: bool
    player_id: int


class ReplayBuffer(UniformReplayBuffer[Transition]):
    """Legacy transition API backed by the shared FIFO sampler."""

    def __init__(
        self,
        capacity: int = 100_000,
        seed: int | None = None,
        *,
        ready_size: int = DEFAULT_READY_SIZE,
    ) -> None:
        super().__init__(capacity, seed=seed)
        if ready_size < 1:
            raise ValueError("ready_size must be >= 1")
        self.ready_size = ready_size

    @property
    def is_ready(self) -> bool:
        return len(self) >= self.ready_size
