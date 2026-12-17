from __future__ import annotations

import pytest

from strategy.statistics import (
    paired_cluster_bootstrap,
    stratified_cluster_correlation,
    wilson_interval,
)


def test_statistics_recover_known_paired_effect():
    blocks = {f"seed-{index}": [0.25, 0.15] for index in range(20)}
    effect, low, high = paired_cluster_bootstrap(blocks, samples=500, seed=3)
    assert effect == pytest.approx(0.2)
    assert low is None and high is None  # Degenerate block sample has no estimable uncertainty.
    wilson_low, wilson_high = wilson_interval(60, 100)
    assert wilson_low < 0.6 < wilson_high


def test_clustered_correlation_has_match_level_uncertainty_with_one_model():
    clusters = {
        "heuristic@tournament": {
            f"match-{index}": [
                (float(index % 4), float(index % 2)),
                (float(index % 4 + 1), float(index % 2)),
                (float(index % 4 + 2), float(index % 2)),
            ]
            for index in range(20)
        }
    }
    effect, low, high, p_value, models = stratified_cluster_correlation(
        clusters, samples=200, seed=7
    )
    assert models.keys() == {"heuristic@tournament"}
    assert low < high
    assert low <= effect <= high
    assert p_value is None  # Percentile bootstrap does not supply a hypothesis test.
