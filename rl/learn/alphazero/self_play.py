"""MCTS self-play generation for AlphaZero-style experiments."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from games.four_in_a_row.game import FourInARowGame
from rl.learn.alphazero.mcts import ValueFn, mcts_visit_policy
from rl.learn.common.encoding import encode_board_planes


@dataclass(frozen=True)
class SelfPlayConfig:
    games: int = 1
    rows: int = 6
    cols: int = 7
    connect: int = 4
    mcts_iterations: int = 64
    temperature: float = 1.0
    max_turns: int | None = None
    seed: int | None = None


@dataclass(frozen=True)
class SelfPlayExample:
    planes: list[list[list[float]]]
    visit_policy: list[float]
    value: float
    player_id: int
    turn: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class _PendingExample:
    planes: list[list[list[float]]]
    visit_policy: list[float]
    player_id: int
    turn: int


def generate_self_play(
    config: SelfPlayConfig | None = None,
    *,
    value_fn: ValueFn | None = None,
) -> list[SelfPlayExample]:
    cfg = config or SelfPlayConfig()
    rng = random.Random(cfg.seed)
    game = FourInARowGame(rows=cfg.rows, cols=cfg.cols, connect=cfg.connect, seed=cfg.seed)
    max_turns = cfg.max_turns or (cfg.rows * cfg.cols)
    examples: list[SelfPlayExample] = []

    for game_index in range(cfg.games):
        state = game.initial_state()
        pending: list[_PendingExample] = []
        turn = 0
        while not game.is_terminal(state) and turn < max_turns:
            player_id = game.current_player(state)
            policy = mcts_visit_policy(
                game,
                state,
                iterations=cfg.mcts_iterations,
                temperature=cfg.temperature,
                value_fn=value_fn,
                seed=None if cfg.seed is None else cfg.seed + game_index * 1000 + turn,
            )
            pending.append(
                _PendingExample(
                    planes=encode_board_planes(state, player_id),
                    visit_policy=policy,
                    player_id=player_id,
                    turn=turn,
                )
            )
            action = _sample_policy(policy, game.legal_actions(state), rng)
            game.apply_action(state, action)
            turn += 1

        if not game.is_terminal(state):
            continue

        rewards = game.rewards(state)
        for item in pending:
            value = 2.0 * rewards.get(item.player_id, 0.5) - 1.0
            examples.append(
                SelfPlayExample(
                    planes=item.planes,
                    visit_policy=item.visit_policy,
                    value=value,
                    player_id=item.player_id,
                    turn=item.turn,
                    metadata={
                        "source": "neural_mcts_self_play" if value_fn else "mcts_self_play",
                        "game_index": game_index,
                        "winner": state.winner,
                        "draw": state.is_draw,
                    },
                )
            )
    return examples


def _sample_policy(policy: list[float], legal_actions: list[int], rng: random.Random) -> int:
    if not legal_actions:
        raise ValueError("Cannot sample from an empty legal-action set")
    total = sum(policy[action] for action in legal_actions)
    if total <= 0.0:
        return rng.choice(legal_actions)
    roll = rng.random() * total
    acc = 0.0
    best = legal_actions[0]
    best_prob = -1.0
    for action in legal_actions:
        prob = policy[action]
        if prob > best_prob:
            best = action
            best_prob = prob
        acc += prob
        if roll <= acc:
            return action
    return best
