"""Regression coverage from tests/test_cleanup.py at 11ff0c4."""

from __future__ import annotations

import pytest


def test_wilson_interval_respects_other_confidence_levels():
    from experiments.evaluation_metrics import win_rate_confidence_interval

    low, high = win_rate_confidence_interval(5, 10, confidence=0.90)
    assert (low, high) == pytest.approx((0.2692718211382672, 0.7307281788617328))
    assert high - low < (
        win_rate_confidence_interval(5, 10, confidence=0.95)[1]
        - win_rate_confidence_interval(5, 10, confidence=0.95)[0]
    )
    with pytest.raises(ValueError, match="confidence"):
        win_rate_confidence_interval(5, 10, confidence=1.0)
    with pytest.raises(ValueError, match="wins"):
        win_rate_confidence_interval(11, 10)
