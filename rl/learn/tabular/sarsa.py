"""SARSA and Expected SARSA for tiny 4IR boards."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from rl.learn.common.env import FourInARowEnv
from rl.learn.common.schedules import LinearSchedule
from rl.learn.tabular.policies import (
    epsilon_greedy_action,
    expected_epsilon_greedy_value,
)
from rl.learn.tabular.q_learning import QTable, TabularTrainingSummary


@dataclass(frozen=True)
class TabularSarsaConfig:
    model_key: str = "sarsa_tabular_4x4"
    rows: int = 4
    cols: int = 4
    connect: int = 4
    episodes: int = 250
    alpha: float = 0.30
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int | None = None
    max_steps_per_episode: int | None = None
    seed: int | None = None


def train_sarsa(config: TabularSarsaConfig | None = None) -> TabularTrainingSummary:
    cfg = config or TabularSarsaConfig()
    return _train_sarsa(cfg, expected=False)


def train_expected_sarsa(config: TabularSarsaConfig | None = None) -> TabularTrainingSummary:
    cfg = config or TabularSarsaConfig(model_key="expected_sarsa_tabular_4x4")
    return _train_sarsa(cfg, expected=True)


def _train_sarsa(cfg: TabularSarsaConfig, *, expected: bool) -> TabularTrainingSummary:
    rng = random.Random(cfg.seed)
    env = FourInARowEnv(rows=cfg.rows, cols=cfg.cols, connect=cfg.connect, seed=cfg.seed)
    q_table = QTable()
    unique: set[Any] = set()
    values_p0: list[float] = []
    eps_steps = cfg.epsilon_decay_steps or max(1, cfg.episodes)
    epsilon = LinearSchedule(cfg.epsilon_start, cfg.epsilon_end, eps_steps)
    max_steps = cfg.max_steps_per_episode or (cfg.rows * cfg.cols)

    for episode in range(cfg.episodes):
        env.reset()
        state_key = env.state_key()
        legal = env.legal_actions()
        action = epsilon_greedy_action(
            q_table.values.get(state_key, {}),
            legal,
            epsilon=epsilon(episode),
            rng=rng,
        )
        for _ in range(max_steps):
            unique.add(state_key)
            result = env.step(action)
            if result.done:
                target = result.reward
                q_table.update(state_key, action, target=target, alpha=cfg.alpha)
                break

            next_key = env.state_key()
            next_legal = env.legal_actions()
            next_q = q_table.values.get(next_key, {})
            next_action = epsilon_greedy_action(
                next_q,
                next_legal,
                epsilon=epsilon(episode),
                rng=rng,
            )
            if expected:
                next_value = expected_epsilon_greedy_value(
                    next_q,
                    next_legal,
                    epsilon=epsilon(episode),
                )
            else:
                next_value = q_table.value(next_key, next_action)
            target = result.reward - cfg.gamma * next_value
            q_table.update(state_key, action, target=target, alpha=cfg.alpha)
            state_key = next_key
            action = next_action
        values_p0.append(env.terminal_value(env.state, 0))

    return TabularTrainingSummary(
        model_key=cfg.model_key,
        episodes=cfg.episodes,
        unique_states=len(unique),
        avg_value_player0=sum(values_p0) / len(values_p0) if values_p0 else 0.0,
        q_table=q_table,
        metadata={
            "rows": cfg.rows,
            "cols": cfg.cols,
            "connect": cfg.connect,
            "alpha": cfg.alpha,
            "gamma": cfg.gamma,
            "expected": expected,
        },
    )
