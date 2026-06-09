"""Scalar schedules for exploration and learning rates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConstantSchedule:
    value: float

    def __call__(self, step: int) -> float:
        return float(self.value)


@dataclass(frozen=True)
class LinearSchedule:
    start: float
    end: float
    steps: int

    def __call__(self, step: int) -> float:
        if self.steps <= 0:
            return float(self.end)
        t = max(0.0, min(1.0, step / self.steps))
        return float(self.start + t * (self.end - self.start))


@dataclass(frozen=True)
class ExponentialSchedule:
    start: float
    end: float
    decay: float

    def __call__(self, step: int) -> float:
        value = self.end + (self.start - self.end) * (self.decay ** max(0, step))
        if self.start >= self.end:
            return max(self.end, value)
        return min(self.end, value)
