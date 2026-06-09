"""Double-DQN wrapper."""

from __future__ import annotations

from dataclasses import dataclass

from rl.learn.dqn.dqn import DQNConfig, DQNTrainingSummary, train_dqn


@dataclass(frozen=True)
class DoubleDQNConfig(DQNConfig):
    model_key: str = "double_dqn_6x7"
    double_dqn: bool = True


def train_double_dqn(config: DoubleDQNConfig | None = None) -> DQNTrainingSummary:
    return train_dqn(config or DoubleDQNConfig())
