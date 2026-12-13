"""Feature-based Q-learning for 4IR."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from agents.base import Agent
from engine.game import Game
from games.four_in_a_row.game import FourInARowGame
from games.four_in_a_row.state import FourInARowState
from rl.learn.common.env import FourInARowEnv
from rl.learn.common.schedules import LinearSchedule
from rl.learn.linear.features import FEATURE_NAMES, features_for_action


@dataclass
class LinearQModel:
    weights: list[float] = field(default_factory=lambda: [0.0] * len(FEATURE_NAMES))

    def predict(
        self,
        game: FourInARowGame,
        state: FourInARowState,
        action: int,
        *,
        player_id: int | None = None,
    ) -> float:
        features = features_for_action(game, state, action, player_id=player_id)
        return sum(weight * value for weight, value in zip(self.weights, features, strict=False))

    def best_value(
        self,
        game: FourInARowGame,
        state: FourInARowState,
        legal_actions: list[int],
    ) -> float:
        if not legal_actions:
            return 0.0
        return max(self.predict(game, state, action) for action in legal_actions)

    def best_action(
        self,
        game: FourInARowGame,
        state: FourInARowState,
        legal_actions: list[int],
    ) -> int:
        if not legal_actions:
            raise ValueError("Cannot select an action with no legal actions")
        return max(legal_actions, key=lambda action: (self.predict(game, state, action), -action))

    def update(
        self,
        game: FourInARowGame,
        state: FourInARowState,
        action: int,
        *,
        target: float,
        alpha: float,
    ) -> float:
        features = features_for_action(game, state, action)
        old = sum(weight * value for weight, value in zip(self.weights, features, strict=False))
        error = target - old
        self.weights = [
            weight + alpha * error * value
            for weight, value in zip(self.weights, features, strict=False)
        ]
        return error


@dataclass(frozen=True)
class LinearQConfig:
    model_key: str = "q_linear_6x7"
    rows: int = 6
    cols: int = 7
    connect: int = 4
    episodes: int = 250
    alpha: float = 0.02
    gamma: float = 0.95
    epsilon_start: float = 0.40
    epsilon_end: float = 0.05
    epsilon_decay_steps: int | None = None
    max_steps_per_episode: int | None = None
    seed: int | None = None


@dataclass(frozen=True)
class LinearQTrainingSummary:
    model_key: str
    episodes: int
    avg_value_player0: float
    weights: dict[str, float]
    model: LinearQModel
    metadata: dict[str, Any] = field(default_factory=dict)


class LinearQAgent(Agent):
    def __init__(self, model: LinearQModel, *, label: str = "linear_q") -> None:
        super().__init__(label=label)
        self.model = model

    def select_action(self, game: Game, state: Any) -> Any:
        if not isinstance(game, FourInARowGame):
            raise TypeError("LinearQAgent requires FourInARowGame")
        legal = game.legal_actions(state)
        if not legal:
            return None
        return self.model.best_action(game, state, legal)


def train_linear_q(config: LinearQConfig | None = None) -> LinearQTrainingSummary:
    cfg = config or LinearQConfig()
    rng = random.Random(cfg.seed)
    env = FourInARowEnv(rows=cfg.rows, cols=cfg.cols, connect=cfg.connect, seed=cfg.seed)
    model = LinearQModel()
    eps_steps = cfg.epsilon_decay_steps or max(1, cfg.episodes)
    epsilon = LinearSchedule(cfg.epsilon_start, cfg.epsilon_end, eps_steps)
    max_steps = cfg.max_steps_per_episode or (cfg.rows * cfg.cols)
    values_p0: list[float] = []

    for episode in range(cfg.episodes):
        env.reset()
        for _ in range(max_steps):
            legal = env.legal_actions()
            if rng.random() < epsilon(episode):
                action = rng.choice(legal)
            else:
                action = model.best_action(env.game, env.state, legal)

            state_before = env.game.clone_state(env.state)
            result = env.step(action)
            if result.done:
                target = result.reward
            else:
                target = -cfg.gamma * model.best_value(
                    env.game,
                    env.state,
                    result.next_legal_actions,
                )
            model.update(env.game, state_before, action, target=target, alpha=cfg.alpha)
            if result.done:
                break
        values_p0.append(env.terminal_value(env.state, 0))

    return LinearQTrainingSummary(
        model_key=cfg.model_key,
        episodes=cfg.episodes,
        avg_value_player0=sum(values_p0) / len(values_p0) if values_p0 else 0.0,
        weights=dict(zip(FEATURE_NAMES, model.weights, strict=False)),
        model=model,
        metadata={
            "rows": cfg.rows,
            "cols": cfg.cols,
            "connect": cfg.connect,
            "alpha": cfg.alpha,
            "gamma": cfg.gamma,
        },
    )
