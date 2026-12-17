"""Bootstrap games, self-play, optimizer steps and evaluation."""

from __future__ import annotations

import json
import math
import random
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from games.four_in_a_row.game import FourInARowGame
from games.four_in_a_row.state import FourInARowState
from rl.games.four_in_a_row.checkpoints import (
    _checkpoint_payload,
    _load_checkpoint,
    _save_checkpoint,
    _write_history,
)
from rl.games.four_in_a_row.config import (
    FourInARowTrainingConfig,
)
from rl.games.four_in_a_row.encoding import (
    TrainingExample,
    encode_state_planes,
)
from rl.games.four_in_a_row.models import MODEL_TINY, build_four_in_a_row_model
from rl.games.four_in_a_row.optimization import (
    _require_torch,
    _sample_weight_tensor,
    _weighted_mean,
)
from rl.torch_backend import F, torch


def train_four_in_a_row(
    config: FourInARowTrainingConfig,
) -> list[dict[str, Any]]:
    """Train the tiny CNN and return per-iteration metrics."""
    _require_torch()
    resume_payload = _checkpoint_payload(Path(config.resume_from)) if config.resume_from else None
    if config.seed is not None:
        torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    game = FourInARowGame(seed=config.seed)
    model = build_four_in_a_row_model(MODEL_TINY, rows=6, cols=7)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    buffer: deque[TrainingExample] = deque(maxlen=config.replay_capacity)
    history: list[dict[str, Any]] = []
    run_dir = Path(config.checkpoint_dir) / "four_in_a_row"
    games_path = run_dir / "games.jsonl"
    start_iteration = 0

    if resume_payload is not None:
        loaded_history, start_iteration = _load_checkpoint(resume_payload, model, optimizer)
        history.extend(loaded_history)
    run_dir.mkdir(parents=True, exist_ok=True)
    previous_total_games = (
        int(history[-1].get("total_games", start_iteration * config.games_per_iteration))
        if history
        else start_iteration * config.games_per_iteration
    )

    for local_iteration in range(1, config.iterations + 1):
        iteration = start_iteration + local_iteration
        source = "heuristic" if local_iteration <= config.bootstrap_iterations else "self_play"
        generated = _generate_games(
            game=game,
            model=model,
            rng=rng,
            games=config.games_per_iteration,
            source=source,
            policy_temperature=config.policy_temperature,
            exploration=config.exploration,
        )
        buffer.extend(generated.examples)
        if config.save_games:
            _append_game_summaries(games_path, iteration, source, generated.games)

        train_metrics = _train_steps(
            model=model,
            optimizer=optimizer,
            buffer=buffer,
            rng=rng,
            batch_size=config.batch_size,
            steps=config.train_steps,
        )
        eval_metrics = (
            _evaluate_vs_heuristic(game, model, rng, config.eval_games)
            if config.eval_games > 0
            else {}
        )
        row: dict[str, Any] = {
            "iteration": iteration,
            "source": source,
            "games": config.games_per_iteration,
            "total_games": previous_total_games + local_iteration * config.games_per_iteration,
            "examples": len(generated.examples),
            "buffer_size": len(buffer),
            **train_metrics,
            **eval_metrics,
        }
        history.append(row)

        if config.save_every > 0 and iteration % config.save_every == 0:
            _save_checkpoint(run_dir, model, optimizer, game, iteration, history)
        _write_history(run_dir, history)

    _save_checkpoint(run_dir, model, optimizer, game, start_iteration + config.iterations, history)
    return history


@dataclass(frozen=True)
class _GeneratedBatch:
    examples: list[TrainingExample]
    games: list[dict[str, Any]]


@dataclass(frozen=True)
class _PendingExample:
    planes: list[list[list[float]]]
    policy: list[float]
    player_id: int


def _generate_games(
    *,
    game: FourInARowGame,
    model: Any,
    rng: random.Random,
    games: int,
    source: str,
    policy_temperature: float,
    exploration: float,
) -> _GeneratedBatch:
    examples: list[TrainingExample] = []
    summaries: list[dict[str, Any]] = []
    for _ in range(games):
        state = game.initial_state()
        pending: list[_PendingExample] = []
        moves: list[int] = []
        while not game.is_terminal(state):
            player_id = game.current_player(state)
            planes = encode_state_planes(state, player_id)
            if source == "heuristic":
                policy = _heuristic_policy(game, state, player_id, policy_temperature, exploration)
            else:
                policy = _model_policy(model, state, player_id, policy_temperature, exploration)
            action = _sample_policy(policy, rng)
            pending.append(_PendingExample(planes, policy, player_id))
            moves.append(action)
            game.apply_action(state, action)

        rewards = game.rewards(state)
        for item in pending:
            examples.append(
                TrainingExample(
                    planes=item.planes,
                    policy=item.policy,
                    value=2.0 * rewards.get(item.player_id, 0.5) - 1.0,
                )
            )
        summaries.append(
            {
                "moves": moves,
                "winner": state.winner,
                "draw": state.is_draw,
                "plies": len(moves),
            }
        )
    return _GeneratedBatch(examples=examples, games=summaries)


def _heuristic_policy(
    game: FourInARowGame,
    state: FourInARowState,
    player_id: int,
    temperature: float,
    exploration: float,
) -> list[float]:
    scores = [-math.inf] * state.cols
    for action in game.legal_actions(state):
        undo = game.apply_action(state, action)
        try:
            if game.is_terminal(state):
                score = 2.0 * game.rewards(state).get(player_id, 0.5) - 1.0
            else:
                score = game.heuristic(state, player_id)
            scores[action] = score
        finally:
            game.undo_action(state, undo)
    return _softmax_legal(scores, game.legal_actions(state), temperature, exploration)


def _model_policy(
    model: Any,
    state: FourInARowState,
    player_id: int,
    temperature: float,
    exploration: float,
) -> list[float]:
    planes = encode_state_planes(state, player_id)
    x = torch.tensor([planes], dtype=torch.float32)
    with torch.no_grad():
        logits, _ = model(x)
    scores = logits[0].tolist()
    legal = state.legal_moves()
    return _softmax_legal(scores, legal, temperature, exploration)


def _softmax_legal(
    scores: Sequence[float],
    legal_actions: Sequence[int],
    temperature: float,
    exploration: float,
) -> list[float]:
    policy = [0.0] * len(scores)
    if not legal_actions:
        return policy
    temp = max(temperature, 1e-6)
    legal_scores = [scores[a] for a in legal_actions]
    shift = max(legal_scores)
    weights = [math.exp((s - shift) / temp) for s in legal_scores]
    total = sum(weights)
    for action, weight in zip(legal_actions, weights, strict=False):
        policy[action] = weight / total
    eps = max(0.0, min(1.0, exploration))
    if eps > 0.0:
        uniform = 1.0 / len(legal_actions)
        for action in legal_actions:
            policy[action] = (1.0 - eps) * policy[action] + eps * uniform
    return policy


def _sample_policy(policy: Sequence[float], rng: random.Random) -> int:
    roll = rng.random()
    acc = 0.0
    best = 0
    best_p = -1.0
    for action, prob in enumerate(policy):
        if prob > best_p:
            best = action
            best_p = prob
        acc += prob
        if roll <= acc:
            return action
    return best


def _train_steps(
    *,
    model: Any,
    optimizer: Any,
    buffer: deque[TrainingExample],
    rng: random.Random,
    batch_size: int,
    steps: int,
) -> dict[str, float]:
    if not buffer or steps <= 0:
        return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}

    losses: list[float] = []
    policy_losses: list[float] = []
    value_losses: list[float] = []
    items = list(buffer)
    for _ in range(steps):
        batch = rng.sample(items, k=min(batch_size, len(items)))
        x = torch.tensor([ex.planes for ex in batch], dtype=torch.float32)
        target_policy = torch.tensor([ex.policy for ex in batch], dtype=torch.float32)
        target_value = torch.tensor([ex.value for ex in batch], dtype=torch.float32)
        weights = _sample_weight_tensor(batch)

        logits, values = model(x)
        policy_per_item = -(target_policy * F.log_softmax(logits, dim=1)).sum(dim=1)
        value_per_item = F.mse_loss(values, target_value, reduction="none")
        policy_loss = _weighted_mean(policy_per_item, weights)
        value_loss = _weighted_mean(
            value_per_item,
            weights * torch.tensor([ex.value_weight for ex in batch], dtype=torch.float32),
        )
        loss = policy_loss + value_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(float(loss.item()))
        policy_losses.append(float(policy_loss.item()))
        value_losses.append(float(value_loss.item()))

    return {
        "loss": sum(losses) / len(losses),
        "policy_loss": sum(policy_losses) / len(policy_losses),
        "value_loss": sum(value_losses) / len(value_losses),
    }


def _evaluate_vs_heuristic(
    game: FourInARowGame,
    model: Any,
    rng: random.Random,
    games: int,
) -> dict[str, float]:
    wins = 0
    draws = 0
    total = 0
    for i in range(games):
        model_player = i % 2
        state = game.initial_state()
        while not game.is_terminal(state):
            pid = game.current_player(state)
            if pid == model_player:
                policy = _model_policy(model, state, pid, temperature=0.05, exploration=0.0)
            else:
                policy = _heuristic_policy(game, state, pid, temperature=0.05, exploration=0.0)
            action = _sample_policy(policy, rng)
            game.apply_action(state, action)
        if state.is_draw:
            draws += 1
        elif state.winner == model_player:
            wins += 1
        total += 1
    return {
        "eval_games": float(total),
        "eval_win_rate_vs_heuristic": wins / total if total else 0.0,
        "eval_draw_rate_vs_heuristic": draws / total if total else 0.0,
    }


def _append_game_summaries(
    path: Path,
    iteration: int,
    source: str,
    games: Iterable[dict[str, Any]],
) -> None:
    with path.open("a", encoding="utf-8") as f:
        for game in games:
            f.write(json.dumps({"iteration": iteration, "source": source, **game}) + "\n")
