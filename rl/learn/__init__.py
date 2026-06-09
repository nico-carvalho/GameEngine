"""Experimental RL learning ladder for 4-in-a-row.

This package is intentionally separate from the production 4IR checkpoint
trainer in :mod:`rl.four_in_a_row_cnn`. Modules here are small experiments
that make each learning step explicit before a model graduates into the
production ``rl`` key.
"""

from rl.learn.common.registry import (
    PRODUCTION_MODEL_KEY,
    ExperimentSpec,
    ModelSpec,
    get_experiment,
    list_experiments,
    list_models,
)

__all__ = [
    "PRODUCTION_MODEL_KEY",
    "ExperimentSpec",
    "ModelSpec",
    "get_experiment",
    "list_experiments",
    "list_models",
]
