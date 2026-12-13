"""Shared match-result aggregation helpers for benchmarks."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any


def latency_label(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.1f}ms"


def seat_outcome(rewards: dict[int, float], player_id: int) -> str:
    """Classify a seat against the top reward, including shared winners and solo play."""
    reward = rewards.get(player_id, 0.0)
    if len(rewards) == 1:
        return "win" if reward > 0 else "loss"
    best = max(rewards.values(), default=0.0)
    if reward < best:
        return "loss"
    return "draw" if sum(value == best for value in rewards.values()) > 1 else "win"


@dataclass
class MatchMetrics:
    """Per-agent W/L/D, reward, and latency aggregate."""

    label: str
    wins: int = 0
    losses: int = 0
    draws: int = 0
    total_games: int = 0
    total_reward: float = 0.0
    decision_times: list[float] = field(default_factory=list)

    @property
    def win_rate(self) -> float:
        return self.wins / self.total_games if self.total_games else 0.0

    @property
    def avg_reward(self) -> float:
        return self.total_reward / self.total_games if self.total_games else 0.0

    @property
    def avg_decision_time(self) -> float:
        return statistics.mean(self.decision_times) if self.decision_times else 0.0

    @property
    def p95_decision_time(self) -> float:
        return percentile(self.decision_times, 0.95)

    @property
    def p50_decision_time(self) -> float:
        return percentile(self.decision_times, 0.50)

    @property
    def max_decision_time(self) -> float:
        return max(self.decision_times, default=0.0)

    @property
    def avg_decision_ms(self) -> float:
        return self.avg_decision_time * 1000.0

    @property
    def p95_decision_ms(self) -> float:
        return self.p95_decision_time * 1000.0

    @property
    def p50_decision_ms(self) -> float:
        return self.p50_decision_time * 1000.0

    @property
    def max_decision_ms(self) -> float:
        return self.max_decision_time * 1000.0

    def record_match_result(self, result: Any, player_id: int) -> None:
        self.total_games += 1
        reward = result.rewards.get(player_id, 0.0)
        self.total_reward += reward
        outcome = (
            "loss"
            if not getattr(result, "score_eligible", True)
            and result.abort_reason != "IllegalActionError"
            else seat_outcome(result.rewards, player_id)
        )
        if outcome == "win":
            self.wins += 1
        elif outcome == "draw":
            self.draws += 1
        else:
            self.losses += 1
        self.decision_times.extend(
            move.elapsed_sec for move in result.moves if move.player_id == player_id
        )

    def summary(self) -> str:
        return (
            f"{self.label}: "
            f"WR={self.win_rate:.1%} "
            f"({self.wins}W/{self.losses}L/{self.draws}D) "
            f"avg_reward={self.avg_reward:.3f} "
            f"avg_time={self.avg_decision_ms:.1f}ms "
            f"p95_time={self.p95_decision_ms:.1f}ms"
        )


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(int(len(ordered) * q), len(ordered) - 1)
    return ordered[idx]
