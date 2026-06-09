"""
Experience replay buffer for reinforcement learning.

Stores (state, action, reward, next_state, done) transitions collected
during self-play for off-policy training.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, List, Optional


@dataclass
class Transition:
    """A single experience transition."""
    state: Any
    action: Any
    reward: float
    next_state: Any
    done: bool
    player_id: int


class ReplayBuffer:
    """Fixed-size FIFO replay buffer with uniform sampling."""

    def __init__(self, capacity: int = 100_000, seed: Optional[int] = None) -> None:
        self.capacity = capacity
        self._buffer: Deque[Transition] = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    def push(self, transition: Transition) -> None:
        self._buffer.append(transition)

    def sample(self, batch_size: int) -> List[Transition]:
        k = min(batch_size, len(self._buffer))
        return self._rng.sample(list(self._buffer), k)

    def __len__(self) -> int:
        return len(self._buffer)

    @property
    def is_ready(self) -> bool:
        return len(self._buffer) >= 64

    def clear(self) -> None:
        self._buffer.clear()
