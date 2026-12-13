"""
Evaluation metrics for comparing agent performance.

Provides statistical tools for analyzing tournament and benchmark results.
"""

from __future__ import annotations

import math
import statistics

from engine.environment import MatchResult


def compute_elo(
    results: list[MatchResult],
    initial_elo: float = 1500.0,
    k_factor: float = 32.0,
) -> dict[str, float]:
    """Compute Elo ratings from a series of 2-player match results.

    Returns a dict mapping agent_label -> Elo rating.
    """
    elos: dict[str, float] = {}

    for result in results:
        if len(result.agent_labels) != 2:
            continue

        labels = [result.agent_labels[0], result.agent_labels[1]]
        for lbl in labels:
            if lbl not in elos:
                elos[lbl] = initial_elo

        r0 = elos[labels[0]]
        r1 = elos[labels[1]]

        e0 = 1.0 / (1.0 + 10.0 ** ((r1 - r0) / 400.0))
        e1 = 1.0 - e0

        s0 = result.rewards.get(0, 0.5)
        s1 = result.rewards.get(1, 0.5)

        elos[labels[0]] = r0 + k_factor * (s0 - e0)
        elos[labels[1]] = r1 + k_factor * (s1 - e1)

    return elos


def win_rate_confidence_interval(
    wins: int, total: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Wilson score interval for binomial proportion."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    if total < 0 or not 0 <= wins <= total:
        raise ValueError("wins and total must satisfy 0 <= wins <= total")
    if total == 0:
        return (0.0, 1.0)

    # Preserve the rounded 95%/99% intervals in historical callers. Other
    # confidence levels use their actual normal quantile, rather than 99%.
    rounded_quantiles = {0.95: 1.96, 0.99: 2.576}
    z = rounded_quantiles.get(confidence)
    if z is None:
        z = statistics.NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    p_hat = wins / total
    denom = 1 + z * z / total
    center = (p_hat + z * z / (2 * total)) / denom
    spread = z * math.sqrt((p_hat * (1 - p_hat) + z * z / (4 * total)) / total) / denom

    return (max(0.0, center - spread), min(1.0, center + spread))


def score_distribution(results: list[MatchResult], player_label: str) -> dict[str, float]:
    """Compute score distribution statistics for an agent."""
    rewards = []
    for r in results:
        for pid, lbl in r.agent_labels.items():
            if lbl == player_label:
                rewards.append(r.rewards.get(pid, 0.0))

    if not rewards:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "median": 0.0}

    return {
        "mean": statistics.mean(rewards),
        "std": statistics.stdev(rewards) if len(rewards) > 1 else 0.0,
        "min": min(rewards),
        "max": max(rewards),
        "median": statistics.median(rewards),
    }
