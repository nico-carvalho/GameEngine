"""Aggregation and gate helpers for scorecards."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from experiments.scoring_types import GateResult, ScoringSuite


@dataclass
class ScoreAccumulator:
    """Mutable aggregation state for a score run."""

    wins: int = 0
    losses: int = 0
    draws: int = 0
    total_games: int = 0
    clean_games: int = 0
    total_reward: float = 0.0
    total_rank: float = 0.0
    top_reward_games: int = 0
    decision_times: list[float] = field(default_factory=list)
    abort_reasons: dict[str, int] = field(default_factory=dict)

    def record(
        self,
        *,
        reward: float,
        outcome: str,
        rank: float,
        top_reward: bool,
        clean: bool,
        decision_times: list[float],
        abort_reason: str | None,
    ) -> None:
        self.total_games += 1
        self.total_reward += reward
        self.total_rank += rank
        self.top_reward_games += 1 if top_reward else 0
        self.clean_games += 1 if clean else 0
        self.decision_times.extend(decision_times)
        if outcome == "win":
            self.wins += 1
        elif outcome == "loss":
            self.losses += 1
        else:
            self.draws += 1
        if not clean:
            reason = abort_reason or "unknown"
            self.abort_reasons[reason] = self.abort_reasons.get(reason, 0) + 1

    def merge(self, other: ScoreAccumulator) -> None:
        self.wins += other.wins
        self.losses += other.losses
        self.draws += other.draws
        self.total_games += other.total_games
        self.clean_games += other.clean_games
        self.total_reward += other.total_reward
        self.total_rank += other.total_rank
        self.top_reward_games += other.top_reward_games
        self.decision_times.extend(other.decision_times)
        for reason, count in other.abort_reasons.items():
            self.abort_reasons[reason] = self.abort_reasons.get(reason, 0) + count

    @property
    def avg_reward(self) -> float:
        return safe_div(self.total_reward, self.total_games)

    @property
    def avg_rank(self) -> float:
        return safe_div(self.total_rank, self.total_games)

    @property
    def top_reward_rate(self) -> float:
        return safe_div(self.top_reward_games, self.total_games)

    @property
    def clean_game_rate(self) -> float:
        return safe_div(self.clean_games, self.total_games)

    @property
    def avg_decision_ms(self) -> float:
        return mean_ms(self.decision_times)

    @property
    def p95_decision_ms(self) -> float:
        return percentile_ms(self.decision_times, 0.95)


def scorecard_gates(
    *,
    clean_game_rate: float,
    avg_reward: float,
    avg_decision_ms: float | None,
    p95_decision_ms: float | None,
    suite: ScoringSuite,
    max_avg_decision_ms: float | None,
    max_p95_decision_ms: float | None,
) -> list[GateResult]:
    gates = [
        min_gate("clean_game_rate", clean_game_rate, suite.min_clean_game_rate),
    ]
    if suite.min_avg_reward is not None:
        gates.append(min_gate("avg_reward", avg_reward, suite.min_avg_reward))
    if max_avg_decision_ms is not None:
        gates.append(
            max_gate("avg_decision_ms", avg_decision_ms, max_avg_decision_ms)
            if avg_decision_ms is not None
            else GateResult("avg_decision_ms", False, None, max_avg_decision_ms, direction="<=")
        )
    if max_p95_decision_ms is not None:
        gates.append(
            max_gate("p95_decision_ms", p95_decision_ms, max_p95_decision_ms)
            if p95_decision_ms is not None
            else GateResult("p95_decision_ms", False, None, max_p95_decision_ms, direction="<=")
        )
    return gates


def min_gate(name: str, value: float, threshold: float) -> GateResult:
    return GateResult(
        name=name,
        passed=value >= threshold,
        value=value,
        threshold=threshold,
        margin=value - threshold,
        direction=">=",
    )


def max_gate(name: str, value: float, threshold: float) -> GateResult:
    return GateResult(
        name=name,
        passed=value <= threshold,
        value=value,
        threshold=threshold,
        margin=threshold - value,
        direction="<=",
    )


def safe_div(numerator: float, denominator: int | float) -> float:
    return numerator / denominator if denominator else 0.0


def mean_ms(values_sec: list[float]) -> float:
    return statistics.mean(values_sec) * 1000.0 if values_sec else 0.0


def percentile_ms(values_sec: list[float], q: float) -> float:
    if not values_sec:
        return 0.0
    ordered = sorted(values_sec)
    idx = min(int(len(ordered) * q), len(ordered) - 1)
    return ordered[idx] * 1000.0


__all__ = [
    "ScoreAccumulator",
    "max_gate",
    "mean_ms",
    "min_gate",
    "percentile_ms",
    "safe_div",
    "scorecard_gates",
]
