"""Dependency-light statistical estimators used by the atlas."""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TypeAlias

NumericPair: TypeAlias = tuple[float, float]
Interval: TypeAlias = tuple[float | None, float | None, float | None]
NumericStrata: TypeAlias = Mapping[Any, Mapping[str, Sequence[float]]]
ContrastStrata: TypeAlias = Mapping[Any, Mapping[str, Sequence[tuple[float, bool]]]]
DEFAULT_CONFIDENCE = 0.95
DEFAULT_BOOTSTRAP_SAMPLES = 500
INITIATIVE_BOOTSTRAP_SAMPLES = 1000
SIGN_FLIP_SAMPLES = 32767
STATISTICS_SEED = 42
PRACTICAL_EFFECT_WIN_SHARE = 0.03


def _validate_finite(values: Iterable[float]) -> None:
    if any(not math.isfinite(value) for value in values):
        raise ValueError("observations must be finite")


def _validate_sampling(samples: int, confidence: float) -> None:
    if not isinstance(samples, int) or isinstance(samples, bool) or samples < 2:
        raise ValueError("bootstrap samples must be >= 2")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")


def _stratum_means(strata: NumericStrata) -> dict[Any, dict[str, float]]:
    return {
        name: {key: statistics.fmean(values) for key, values in blocks.items() if values}
        for name, blocks in strata.items()
    }


def cluster_sign_flip_p(
    strata: NumericStrata, *, samples: int = SIGN_FLIP_SAMPLES, seed: int = STATISTICS_SEED
) -> float | None:
    """Two-sided paired randomization test under symmetric block contrasts.

    Shared seeds receive the same random sign across instruments. This tests
    policy-relative paired contrasts, not causal effects of model assignment.
    Degenerate empirical samples deliberately have unavailable inference.
    """
    _validate_sampling(samples, DEFAULT_CONFIDENCE)
    _validate_finite(
        value for blocks in strata.values() for values in blocks.values() for value in values
    )
    means = _stratum_means(strata)
    if not means or any(
        len(blocks) < 2 or len(set(blocks.values())) < 2 for blocks in means.values()
    ):
        return None
    # Collapse the linear statistic before drawing signs. A seed shared by
    # several models must receive one common sign.
    weights: dict[str, float] = {}
    for blocks in means.values():
        for key, value in blocks.items():
            weights[key] = weights.get(key, 0.0) + value / len(blocks)
    coefficients = [weights[k] for k in sorted(weights) if weights[k]]
    observed = abs(math.fsum(coefficients))
    if not observed:
        return 1.0
    n = len(coefficients)
    if min(coefficients) > 0 or max(coefficients) < 0:
        return 2.0 ** (1 - n)
    rng = random.Random(seed)
    exact = n <= 14
    count = (1 << (n - 1)) if exact else samples
    exceedances = 0
    for i in range(count):
        signs = i if exact else rng.getrandbits(n - 1)
        value = abs(math.fsum(-v if (signs >> j) & 1 else v for j, v in enumerate(coefficients)))
        exceedances += value >= observed
    return exceedances / count if exact else (exceedances + 1) / (count + 1)


def stratified_cluster_mean(
    strata: NumericStrata,
    *,
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = STATISTICS_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> Interval:
    """Equal instrument weights; resample paired seeds, preserving all strata."""
    _validate_sampling(samples, confidence)
    _validate_finite(
        value for blocks in strata.values() for values in blocks.values() for value in values
    )
    means = _stratum_means(strata)
    means = {name: blocks for name, blocks in means.items() if blocks}
    if not means:
        return None, None, None
    effect = statistics.fmean(statistics.fmean(blocks.values()) for blocks in means.values())
    if not math.isfinite(effect):
        raise ValueError("observations must be finite")
    if any(len(blocks) < 2 for blocks in means.values()):
        return effect, None, None
    # A common index draw preserves covariance between instruments sharing seeds.
    keys = sorted({key for blocks in means.values() for key in blocks})
    rng = random.Random(seed)
    draws = []
    for _ in range(samples):
        selected = rng.choices(keys, k=len(keys))
        values = [[blocks[key] for key in selected if key in blocks] for blocks in means.values()]
        if all(values):
            draws.append(statistics.fmean(statistics.fmean(group) for group in values))
    return _bootstrap_interval(effect, draws, samples, confidence)


def stratified_cluster_contrast(
    strata: ContrastStrata,
    *,
    point_only: bool = False,
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = STATISTICS_SEED,
    confidence: float = DEFAULT_CONFIDENCE,
) -> Interval:
    """Within-stratum bin-versus-baseline association, equal seed/stratum weights.

    Each block contains (outcome, belongs_to_bin) pairs. Repeated decisions
    first collapse within a seed, so a long game has no extra outcome weight.
    The baseline is recomputed in every resample.
    """
    _validate_sampling(samples, confidence)
    _validate_finite(
        value for blocks in strata.values() for pairs in blocks.values() for value, _ in pairs
    )

    summaries: dict[Any, dict[str, tuple[float, float | None]]] = {}
    for name, blocks in strata.items():
        cell = {}
        for key, pairs in blocks.items():
            selected_values = [v for v, chosen in pairs if chosen]
            cell[key] = (
                statistics.fmean(v for v, _ in pairs),
                statistics.fmean(selected_values) if selected_values else None,
            )
        if any(value is not None for _, value in cell.values()):
            summaries[name] = cell
    if not summaries:
        return None, None, None

    def estimate(cell: dict[str, tuple[float, float | None]], keys: Iterable[str]) -> float | None:
        baseline = []
        members = []
        for key in keys:
            if key in cell:
                total, member = cell[key]
                baseline.append(total)
                if member is not None:
                    members.append(member)
        return statistics.fmean(members) - statistics.fmean(baseline) if members else None

    estimates = [estimate(cell, cell) for cell in summaries.values()]

    def combine(values: Sequence[float | None]) -> float:
        models: dict[Any, list[float]] = {}
        for name, value in zip(summaries, values, strict=True):
            if value is not None:
                models.setdefault(name[0] if isinstance(name, tuple) else name, []).append(value)
        return statistics.fmean(statistics.fmean(v) for v in models.values())

    effect = combine(estimates)
    if point_only or any(
        sum(member is not None for _, member in blocks.values()) < 2
        for blocks in summaries.values()
    ):
        return effect, None, None
    keys = sorted({key for blocks in summaries.values() for key in blocks})
    rng = random.Random(seed)
    draws = []
    for _ in range(samples):
        selected = rng.choices(keys, k=len(keys))
        values = [estimate(blocks, selected) for blocks in summaries.values()]
        if all(value is not None for value in values):
            draws.append(combine(values))
    return _bootstrap_interval(effect, draws, samples, confidence)


def _bootstrap_interval(
    effect: float, draws: list[float], requested: int, confidence: float = DEFAULT_CONFIDENCE
) -> Interval:
    if not math.isfinite(effect) or any(not math.isfinite(value) for value in draws):
        raise ValueError("observations must be finite")
    if len(draws) < requested * 0.95 or len(set(draws)) < 2:
        return effect, None, None
    draws.sort()
    tail = (1.0 - confidence) / 2
    return (
        effect,
        draws[int(tail * len(draws))],
        draws[min(len(draws) - 1, int((1 - tail) * len(draws)))],
    )


def mean_ci(
    values: Sequence[float], confidence: float = DEFAULT_CONFIDENCE
) -> tuple[float | None, float | None, float | None]:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if not values:
        return (None, None, None)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("observations must be finite")
    mean = statistics.fmean(values)
    if len(values) == 1 or len(set(values)) == 1:
        return (mean, None, None)
    z = statistics.NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    margin = z * statistics.stdev(values) / math.sqrt(len(values))
    return (mean, mean - margin, mean + margin)


def wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return (max(0.0, center - margin), min(1.0, center + margin))


def paired_cluster_bootstrap(
    effects_by_block: dict[str, list[float]],
    *,
    samples: int = 2_000,
    seed: int = 42,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float | None, float | None, float | None]:
    _validate_sampling(samples, confidence)
    if not effects_by_block:
        return (None, None, None)
    blocks = sorted(effects_by_block)
    if any(
        not values or not all(math.isfinite(value) for value in values)
        for values in effects_by_block.values()
    ):
        raise ValueError("Blocks must contain finite observations")
    block_means = [statistics.fmean(effects_by_block[key]) for key in blocks]
    effect = statistics.fmean(block_means)
    if len(block_means) < 2 or len(set(block_means)) == 1:
        return (effect, None, None)
    rng = random.Random(seed)
    draws = []
    for _ in range(samples):
        draws.append(statistics.fmean(rng.choice(block_means) for _ in block_means))
    draws.sort()
    return _bootstrap_interval(effect, draws, samples, confidence)


def total_variation(a: dict[str, float], b: dict[str, float]) -> float:
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(key, 0.0) - b.get(key, 0.0)) for key in keys)


def benjamini_hochberg(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    cutoff = -1
    for rank, (_, value) in enumerate(indexed, start=1):
        if value <= alpha * rank / len(indexed):
            cutoff = rank
    accepted = [False] * len(p_values)
    for rank, (index, _) in enumerate(indexed, start=1):
        accepted[index] = rank <= cutoff
    return accepted


def normal_p_value(effect: float, ci_low: float, ci_high: float) -> float:
    """Approximate a two-sided p-value from a normal 95% interval."""
    if ci_low is None or ci_high is None:
        return 1.0
    standard_error = (ci_high - ci_low) / (2.0 * 1.959963984540054)
    if standard_error <= 0.0:
        return 1.0
    z = abs(effect / standard_error)
    return 2.0 * (1.0 - statistics.NormalDist().cdf(z))


def stratified_cluster_correlation(
    clusters_by_stratum: dict[str, dict[str, list[NumericPair]]],
    *,
    samples: int = 500,
    seed: int = 42,
    confidence: float = DEFAULT_CONFIDENCE,
) -> tuple[float | None, float | None, float | None, float | None, dict[str, float]]:
    """Estimate mean within-stratum correlation of independent block means.

    Callers group decisions and paired lineups by seed. Bootstrap draws use
    the same seed indices across model/profile strata and equal stratum weight.
    """
    _validate_sampling(samples, confidence)
    _validate_finite(
        value
        for blocks in clusters_by_stratum.values()
        for pairs in blocks.values()
        for pair in pairs
        for value in pair
    )
    effects = {
        stratum: effect
        for stratum, clusters in sorted(clusters_by_stratum.items())
        if (effect := _correlation(_flatten_clusters(clusters))) is not None
    }
    if not effects:
        return (None, None, None, None, {})
    effect = statistics.fmean(effects.values())
    eligible = {key: clusters_by_stratum[key] for key in effects}
    shared_keys = sorted({key for clusters in eligible.values() for key in clusters})
    rng = random.Random(seed)
    draws = []
    for _ in range(samples):
        selected = rng.choices(shared_keys, k=len(shared_keys))
        values = []
        for clusters in eligible.values():
            pairs = [
                _flatten_clusters({"sample": clusters[key]})[0]
                for key in selected
                if key in clusters
            ]
            values.append(_correlation(pairs))
        if all(value is not None for value in values):
            draws.append(statistics.fmean(value for value in values if value is not None))
    _, low, high = _bootstrap_interval(effect, draws, samples, confidence)
    # A percentile CI is not a null-hypothesis test. Correlations remain
    # descriptive until a suitable cluster-level test is specified.
    return effect, low, high, None, effects


def _flatten_clusters(clusters: dict[str, list[NumericPair]]) -> list[NumericPair]:
    return [
        (statistics.fmean(x for x, _ in pairs), statistics.fmean(y for _, y in pairs))
        for key in sorted(clusters)
        if (pairs := clusters[key])
    ]


def _correlation(pairs: list[NumericPair]) -> float | None:
    if len(pairs) < 3:
        return None
    xs = [pair[0] for pair in pairs]
    ys = [pair[1] for pair in pairs]
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    return statistics.correlation(xs, ys)


__all__ = [
    "benjamini_hochberg",
    "mean_ci",
    "normal_p_value",
    "paired_cluster_bootstrap",
    "stratified_cluster_correlation",
    "total_variation",
    "wilson_interval",
]
