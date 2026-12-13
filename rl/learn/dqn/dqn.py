"""DQN training loop for 4IR."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from agents.base import Agent
from engine.game import Game
from rl.learn.common.encoding import encode_board_planes
from rl.learn.common.env import FourInARowEnv
from rl.learn.common.replay import ReplayBuffer
from rl.learn.common.schedules import LinearSchedule
from rl.learn.dqn.models import build_dqn, require_torch, torch


@dataclass(frozen=True)
class DQNConfig:
    model_key: str = "dqn_6x7"
    rows: int = 6
    cols: int = 7
    connect: int = 4
    episodes: int = 100
    gamma: float = 0.95
    learning_rate: float = 1e-3
    batch_size: int = 64
    replay_capacity: int = 10_000
    min_replay_size: int = 128
    target_update_interval: int = 100
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int | None = None
    max_steps_per_episode: int | None = None
    channels: int = 32
    hidden: int = 128
    seed: int | None = None
    double_dqn: bool = False


@dataclass(frozen=True)
class DQNTransition:
    state_planes: list[list[list[float]]]
    legal_mask: list[int]
    action: int
    reward: float
    next_planes: list[list[list[float]]]
    next_legal_mask: list[int]
    done: bool


@dataclass(frozen=True)
class DQNTrainingSummary:
    model_key: str
    episodes: int
    updates: int
    completed: int
    truncated: int
    avg_value_player0: float | None
    avg_loss: float
    model: Any
    metadata: dict[str, Any] = field(default_factory=dict)


class DQNAgent(Agent):
    def __init__(self, model: Any, *, label: str = "dqn") -> None:
        super().__init__(label=label)
        self.model = model

    def select_action(self, game: Game, state: Any) -> Any:
        require_torch()
        legal = game.legal_actions(state)
        if not legal:
            return None
        player_id = game.current_player(state)
        planes = encode_board_planes(state, player_id)
        x = torch.tensor([planes], dtype=torch.float32)
        mask = torch.tensor(game.legal_actions_mask(state), dtype=torch.bool)
        was_training = bool(getattr(self.model, "training", False))
        self.model.eval()
        with torch.no_grad():
            q_values = self.model(x)[0].masked_fill(~mask, -1e9)
        if was_training:
            self.model.train()
        return int(torch.argmax(q_values).item())


def train_dqn(config: DQNConfig | None = None) -> DQNTrainingSummary:
    cfg = config or DQNConfig()
    require_torch()
    if cfg.seed is not None:
        torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    env = FourInARowEnv(rows=cfg.rows, cols=cfg.cols, connect=cfg.connect, seed=cfg.seed)
    online = build_dqn(rows=cfg.rows, cols=cfg.cols, channels=cfg.channels, hidden=cfg.hidden)
    target = build_dqn(rows=cfg.rows, cols=cfg.cols, channels=cfg.channels, hidden=cfg.hidden)
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg.learning_rate)
    replay: ReplayBuffer[DQNTransition] = ReplayBuffer(cfg.replay_capacity, seed=cfg.seed)
    epsilon = LinearSchedule(
        cfg.epsilon_start,
        cfg.epsilon_end,
        cfg.epsilon_decay_steps or max(1, cfg.episodes * cfg.rows * cfg.cols),
    )
    max_steps = cfg.max_steps_per_episode or (cfg.rows * cfg.cols)
    losses: list[float] = []
    values_p0: list[float] = []
    updates = 0
    global_step = 0

    for _episode in range(cfg.episodes):
        env.reset()
        for _ in range(max_steps):
            player_id = env.current_player()
            state_planes = encode_board_planes(env.state, player_id)
            legal = env.legal_actions()
            legal_mask = env.legal_mask()
            if rng.random() < epsilon(global_step):
                action = rng.choice(legal)
            else:
                action = _greedy_model_action(online, state_planes, legal_mask)

            result = env.step(action)
            next_planes = (
                _zero_planes(cfg.rows, cfg.cols)
                if result.done
                else encode_board_planes(env.state, env.current_player())
            )
            next_mask = [0] * cfg.cols if result.done else env.legal_mask()
            replay.push(
                DQNTransition(
                    state_planes=state_planes,
                    legal_mask=legal_mask,
                    action=action,
                    reward=result.reward,
                    next_planes=next_planes,
                    next_legal_mask=next_mask,
                    done=result.done,
                )
            )

            if len(replay) >= cfg.min_replay_size:
                batch = replay.sample(cfg.batch_size)
                loss = _train_batch(online, target, optimizer, batch, cfg)
                losses.append(loss)
                updates += 1
                if updates % cfg.target_update_interval == 0:
                    target.load_state_dict(online.state_dict())
            global_step += 1
            if result.done:
                values_p0.append(env.terminal_value(env.state, 0))
                break

    return DQNTrainingSummary(
        model_key=cfg.model_key,
        episodes=cfg.episodes,
        completed=len(values_p0),
        truncated=cfg.episodes - len(values_p0),
        updates=updates,
        avg_value_player0=sum(values_p0) / len(values_p0) if values_p0 else None,
        avg_loss=sum(losses) / len(losses) if losses else 0.0,
        model=online,
        metadata={
            "rows": cfg.rows,
            "cols": cfg.cols,
            "connect": cfg.connect,
            "double_dqn": cfg.double_dqn,
        },
    )


def _train_batch(
    online: Any,
    target: Any,
    optimizer: Any,
    batch: list[DQNTransition],
    cfg: DQNConfig,
) -> float:
    states = torch.tensor([item.state_planes for item in batch], dtype=torch.float32)
    actions = torch.tensor([item.action for item in batch], dtype=torch.long)
    rewards = torch.tensor([item.reward for item in batch], dtype=torch.float32)
    next_states = torch.tensor([item.next_planes for item in batch], dtype=torch.float32)
    done = torch.tensor([item.done for item in batch], dtype=torch.bool)
    next_masks = torch.tensor([item.next_legal_mask for item in batch], dtype=torch.bool)

    q_selected = online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        if cfg.double_dqn:
            online_next = online(next_states).masked_fill(~next_masks, -1e9)
            best_next_actions = torch.argmax(online_next, dim=1)
            target_next = target(next_states).masked_fill(~next_masks, -1e9)
            next_q = target_next.gather(1, best_next_actions.unsqueeze(1)).squeeze(1)
        else:
            next_q = target(next_states).masked_fill(~next_masks, -1e9).max(dim=1).values
        next_q = torch.where(done, torch.zeros_like(next_q), next_q)
        targets = rewards - cfg.gamma * next_q

    loss = torch.nn.functional.mse_loss(q_selected, targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())


def _greedy_model_action(model: Any, planes: list[list[list[float]]], mask: list[int]) -> int:
    x = torch.tensor([planes], dtype=torch.float32)
    legal = torch.tensor(mask, dtype=torch.bool)
    model.eval()
    with torch.no_grad():
        q_values = model(x)[0].masked_fill(~legal, -1e9)
    model.train()
    return int(torch.argmax(q_values).item())


def _zero_planes(rows: int, cols: int) -> list[list[list[float]]]:
    return [[[0.0 for _ in range(cols)] for _ in range(rows)] for _ in range(2)]
