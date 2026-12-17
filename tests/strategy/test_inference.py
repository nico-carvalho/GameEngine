"""Regression coverage from tests/test_followup_acceptance.py at 11ff0c4."""

import pytest

from strategy.statistics import (
    cluster_sign_flip_p,
    stratified_cluster_contrast,
    stratified_cluster_mean,
)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("estimator", ["sign_flip", "mean", "contrast"])
def test_nonfinite_blocks_never_produce_inference(value, estimator):
    strata = {"a": {"0": [value], "1": [0.0], "2": [1.0]}}
    with pytest.raises(ValueError, match="finite"):
        if estimator == "contrast":
            stratified_cluster_contrast(
                {"a": {key: [(v, True) for v in values] for key, values in strata["a"].items()}}
            )
        elif estimator == "mean":
            stratified_cluster_mean(strata)
        else:
            cluster_sign_flip_p(strata)
