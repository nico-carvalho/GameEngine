"""Replay buffers shared by DQN-style experiments."""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ReplayTransition:
    state: Any
    action: int
    reward: float
    next_state: Any | None
    next_legal_actions: list[int]
    done: bool
    player_id: int


class ReplayBuffer(Generic[T]):
    def __init__(self, capacity: int, *, seed: int | None = None) -> None:
        if capacity < 1:
            raise ValueError("ReplayBuffer capacity must be >= 1")
        self.capacity = capacity
        self._rng = random.Random(seed)
        self._items: deque[T] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterable[T]:
        return iter(self._items)

    def clear(self) -> None:
        self._items.clear()

    def push(self, item: T) -> None:
        self._items.append(item)

    def extend(self, items: Iterable[T]) -> None:
        for item in items:
            self.push(item)

    def sample(self, batch_size: int) -> list[T]:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        items = list(self._items)
        return self._rng.sample(items, k=min(batch_size, len(items)))


@dataclass(frozen=True)
class PrioritizedItem(Generic[T]):
    item: T
    priority: float


class PrioritizedReplayBuffer(Generic[T]):
    """Small proportional prioritized replay buffer.

    This is deliberately simple: it is enough for learning experiments and
    keeps the production replay buffer untouched.
    """

    def __init__(
        self,
        capacity: int,
        *,
        alpha: float = 0.6,
        seed: int | None = None,
    ) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.alpha = max(0.0, alpha)
        self._rng = random.Random(seed)
        self._items: deque[PrioritizedItem[T]] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._items)

    def push(self, item: T, priority: float = 1.0) -> None:
        self._items.append(PrioritizedItem(item=item, priority=max(priority, 1e-6)))

    def sample(self, batch_size: int) -> list[T]:
        if not self._items:
            return []
        weights = [entry.priority**self.alpha for entry in self._items]
        return [
            entry.item
            for entry in self._rng.choices(list(self._items), weights=weights, k=batch_size)
        ]
