"""Chance-outcome bucketing helper.

Every stochastic game (Schotten Totten, Kingdomino, Odin) has a
``chance_outcomes_bucketed`` override that merges physically-distinct
outcomes which share a heuristic-relevant equivalence class (e.g.
"same card value, any suit"). Before this helper existed those three
overrides each re-implemented the same enumerate-and-count pattern.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Hashable, Iterable, List, Tuple


def bucket_outcomes(
    raw: Iterable[Tuple[Any, float]],
    key: Callable[[Any], Hashable],
) -> List[Tuple[Any, float]]:
    """Merge chance outcomes sharing an equivalence key; sum probabilities.

    Args:
        raw: Pairs of ``(action, probability)`` as returned by
            ``Game.chance_outcomes``. Probabilities must already be
            normalised (the helper does not touch the total — it just
            sums within each bucket).
        key: A function mapping an action to a hashable equivalence key.
            Actions sharing a key are merged; the first one encountered
            becomes the bucket's representative and must itself be a
            legal ``chance_outcomes`` action (per
            ``chance_outcomes_bucketed`` contract).

    Returns:
        ``[(representative_action, aggregate_probability)]`` in insertion
        order of the keys. The total probability is preserved exactly
        (modulo float summation error) — probabilities of merged outcomes
        are added together, so if the input sums to 1.0 the output does too.

    Example:
        >>> outcomes = [(("DRAW", (v, c)), 1/6) for v in (1, 1, 2) for c in (0,)]
        >>> buckets = bucket_outcomes(outcomes, key=lambda a: a[1][0])
        >>> [(k[1][0], round(p, 3)) for k, p in buckets]
        [(1, 0.333), (2, 0.167)]

    Raises:
        AssertionError: (C1 in REFACTOR.md) if the probabilities do not
            sum to 1.0 within 1e-6 tolerance. Stripped under ``python -OO``
            so there's no cost in production.
    """
    reps: Dict[Hashable, Any] = {}
    total: Dict[Hashable, float] = {}
    running_sum = 0.0
    for action, prob in raw:
        k = key(action)
        if k not in reps:
            reps[k] = action
            total[k] = 0.0
        total[k] += prob
        running_sum += prob
    assert abs(running_sum - 1.0) < 1e-6 or running_sum == 0.0, (
        f"bucket_outcomes: input probabilities sum to {running_sum!r}, "
        f"expected 1.0 (±1e-6)."
    )
    return [(reps[k], total[k]) for k in reps]


__all__ = ["bucket_outcomes"]
