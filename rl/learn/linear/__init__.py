"""Linear function-approximation experiments."""

from rl.learn.linear.features import FEATURE_NAMES, features_for_action
from rl.learn.linear.q_linear import LinearQAgent, LinearQConfig, LinearQModel, train_linear_q

__all__ = [
    "FEATURE_NAMES",
    "features_for_action",
    "LinearQAgent",
    "LinearQConfig",
    "LinearQModel",
    "train_linear_q",
]
