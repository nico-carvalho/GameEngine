"""Tiny-board tabular Q-learning for 4-in-a-row."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from agents.base import Agent
from engine.game import Game
from rl.learn.common.encoding import canonical_state_key
from rl.learn.common.env import FourInARowEnv
from rl.learn.common.schedules import LinearSchedule
from rl.learn.tabular.policies import epsilon_greedy_action, greedy_action


@dataclass
class QTable:
    values: dict[Any, dict[int, float]] = field(default_factory=dict)

    def actions(self, state_key: Any) -> dict[int, float]:
        return self.values.setdefault(state_key, {})

    def value(self, state_key: Any, action: int) -> float:
        return self.values.get(state_key, {}).get(action, 0.0)

    def best_value(self, state_key: Any, legal_actions: list[int]) -> float:
        if not legal_actions:
            return 0.0
        row = self.values.get(state_key, {})
        return max(row.get(action, 0.0) for action in legal_actions)

    def update(self, state_key: Any, action: int, *, target: float, alpha: float) -> float:
        row = self.actions(state_key)
        old = row.get(action, 0.0)
        new = old + alpha * (target - old)
        row[action] = new
        return new


@dataclass(frozen=True)
class TabularQConfig:
    model_key: str = "q_tabular_4x4"
    rows: int = 4
    cols: int = 4
    connect: int = 4
    episodes: int = 250
    alpha: float = 0.35
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int | None = None
    max_steps_per_episode: int | None = None
    seed: int | None = None


@dataclass(frozen=True)
class TabularTrainingSummary:
    model_key: str
    episodes: int
    unique_states: int
    avg_value_player0: float
    q_table: QTable
    metadata: dict[str, Any] = field(default_factory=dict)


class TabularQAgent(Agent):
    """Greedy agent backed by a learned side-to-move Q-table."""

    def __init__(self, q_table: QTable, *, label: str = "tabular_q") -> None:
        super().__init__(label=label)
        self.q_table = q_table

    def select_action(self, game: Game, state: Any) -> Any:
        legal = game.legal_actions(state)
        if not legal:
            return None
        key = canonical_state_key(state)
        return greedy_action(self.q_table.values.get(key, {}), legal)


def train_q_learning(config: TabularQConfig | None = None) -> TabularTrainingSummary:
    cfg = config or TabularQConfig()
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
        for _ in range(max_steps):
            state_key = env.state_key()
            unique.add(state_key)
            legal = env.legal_actions()
            action = epsilon_greedy_action(
                q_table.values.get(state_key, {}),
                legal,
                epsilon=epsilon(episode),
                rng=rng,
            )
            result = env.step(action)
            if result.done:
                target = result.reward
            else:
                target = -cfg.gamma * q_table.best_value(
                    result.next_state_key,
                    result.next_legal_actions,
                )
            q_table.update(state_key, action, target=target, alpha=cfg.alpha)
            if result.done:
                break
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
        },
    )
