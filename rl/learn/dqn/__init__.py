"""DQN-style learning experiments."""

from rl.learn.dqn.dqn import DQNAgent, DQNConfig, train_dqn
from rl.learn.dqn.double_dqn import DoubleDQNConfig, train_double_dqn
from rl.learn.dqn.models import FourInARowDQN, build_dqn, torch_available

__all__ = [
    "DQNAgent",
    "DQNConfig",
    "DoubleDQNConfig",
    "FourInARowDQN",
    "build_dqn",
    "torch_available",
    "train_dqn",
    "train_double_dqn",
]
