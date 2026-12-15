"""Tiny policy/value CNN trainer for 4-in-a-row.

This is intentionally game-specific: the board is a fixed 2-channel image
from the current player's perspective, and the policy head has one logit per
column. The data generator supports two sources:

* heuristic-guided play for bootstrap targets;
* model self-play once the network has a useful starting policy.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from games.four_in_a_row.game import FourInARowGame
from games.four_in_a_row.state import FourInARowState
from rl.dataset_split import position_key, require_disjoint, split_positions
from rl.final_holdout import final_digest, final_examples
from rl.four_in_a_row_data import (
    TrainingExample,
    encode_state_planes,
    planes_from_observation_tensor,
    prepare_search_training_examples,
)
from rl.four_in_a_row_models import MODEL_TINY, build_four_in_a_row_model
from rl.provenance import learning_schema, validate_learning_examples, validate_learning_schema
from rl.search_data import SearchDataExample, read_search_data

try:  # pragma: no cover - exercised through skip-aware tests when available.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


@dataclass(frozen=True)
class FourInARowTrainingConfig:
    iterations: int = 100
    games_per_iteration: int = 50
    bootstrap_iterations: int = 10
    train_steps: int = 50
    batch_size: int = 128
    learning_rate: float = 1e-3
    replay_capacity: int = 100_000
    exploration: float = 0.10
    policy_temperature: float = 0.75
    eval_games: int = 10
    save_every: int = 1
    checkpoint_dir: str = "checkpoints"
    resume_from: str | None = None
    seed: int | None = None
    save_games: bool = True


@dataclass(frozen=True)
class FourInARowSearchTrainingConfig:
    """Train the 4IR CNN from search-generated JSONL policy/value targets."""

    dataset_path: str
    epochs: int = 5
    batch_size: int = 128
    learning_rate: float = 1e-3
    value_loss_weight: float = 1.0
    hard_policy_loss_weight: float = 0.0
    checkpoint_dir: str = "checkpoints"
    seed: int | None = None
    mirror_augment: bool = True
    tactical_oversample: int = 0
    tactical_target_override: bool = False
    validation_dataset_path: str | None = None
    validation_fraction: float = 0.0
    model_kind: str = MODEL_TINY
    channels: int = 64
    residual_blocks: int = 4
    best_metric: str = "val_policy_top1"


def latest_checkpoint_path(checkpoint_dir: str | Path = "checkpoints") -> Path:
    return Path(checkpoint_dir) / "four_in_a_row" / "latest.pt"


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


def _selection_score(metrics: dict[str, float], metric: str) -> float:
    if metric not in {
        "val_policy_top1",
        "val_policy_top3",
        "val_loss",
        "val_value_loss",
        "val_value_mae",
        "loss",
    }:
        raise ValueError(f"Unknown best_metric {metric}")
    if metric not in metrics:
        raise ValueError(f"Unavailable best_metric {metric}")
    return metrics[metric] if metric.endswith(("top1", "top3")) else -metrics[metric]


def train_four_in_a_row_from_search_data(
    config: FourInARowSearchTrainingConfig,
) -> list[dict[str, float]]:
    """Train the 4IR CNN from search-generated JSONL examples."""
    rng = random.Random(config.seed)

    raw_examples = read_search_data(config.dataset_path)
    if not raw_examples:
        raise ValueError("Search dataset is empty")
    schema_verified = validate_learning_examples(raw_examples, "four_in_a_row")
    require_disjoint(raw_examples, final_examples())
    raw_train_examples, raw_validation_examples = _split_raw_search_examples(
        raw_examples,
        rng=rng,
        validation_fraction=(
            0.0 if config.validation_dataset_path is not None else config.validation_fraction
        ),
    )

    validation_verified = schema_verified
    if config.validation_dataset_path is not None:
        raw_validation_examples = read_search_data(config.validation_dataset_path)
        require_disjoint(raw_validation_examples, final_examples())
        validation_verified = validate_learning_examples(raw_validation_examples, "four_in_a_row")
        require_disjoint(raw_train_examples, raw_validation_examples)

    _require_torch()
    if config.seed is not None:
        torch.manual_seed(config.seed)

    dataset = prepare_search_training_examples(
        raw_train_examples,
        mirror_augment=config.mirror_augment,
        tactical_oversample=config.tactical_oversample,
        tactical_target_override=config.tactical_target_override,
    )
    examples = list(dataset.examples)
    if not examples:
        raise ValueError("Search dataset is empty")
    validation_examples: list[TrainingExample] = []
    if raw_validation_examples:
        validation_dataset = prepare_search_training_examples(
            raw_validation_examples,
            mirror_augment=config.mirror_augment,
            tactical_oversample=0,
            tactical_target_override=config.tactical_target_override,
        )
        validation_examples = validation_dataset.examples

    train_examples = examples

    game = FourInARowGame()
    model = build_four_in_a_row_model(
        config.model_kind,
        rows=6,
        cols=7,
        channels=config.channels,
        blocks=config.residual_blocks,
    )
    model.training_position_keys = sorted({position_key(example) for example in raw_train_examples})
    model.validation_position_keys = sorted(
        {position_key(example) for example in raw_validation_examples}
    )
    model.validation_lineage_verified = validation_verified
    model.training_lineage_verified = schema_verified
    model.training_dataset_sha256 = hashlib.sha256(
        Path(config.dataset_path).read_bytes()
    ).hexdigest()
    model.validation_dataset_sha256 = (
        hashlib.sha256(Path(config.validation_dataset_path).read_bytes()).hexdigest()
        if config.validation_dataset_path is not None
        else None
    )
    model.value_supervision_verified = all(
        ex.metadata.get("value_source") in {"terminal", "search_bootstrap"}
        for ex in raw_train_examples
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )
    history: list[dict[str, float]] = []
    run_dir = Path(config.checkpoint_dir) / "four_in_a_row"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_score = -float("inf")

    for epoch in range(1, config.epochs + 1):
        rng.shuffle(train_examples)
        metrics = _train_search_epoch(model, optimizer, train_examples, config, rng)
        validation_metrics = (
            _evaluate_search_dataset(model, validation_examples) if validation_examples else {}
        )
        row = {
            "epoch": float(epoch),
            "raw_examples": float(dataset.raw_examples),
            "tactical_examples": float(dataset.tactical_examples),
            **metrics,
            **validation_metrics,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        metric = config.best_metric
        if not validation_examples and metric == "val_policy_top1":
            metric = "loss"
        score = _selection_score(row, metric)
        scheduler.step(score)
        if score > best_score:
            best_score = score
            _save_checkpoint(
                run_dir,
                model,
                optimizer,
                game,
                epoch,
                history,
                config=config,
                filename="best.pt",
            )

    _save_checkpoint(run_dir, model, optimizer, game, config.epochs, history, config=config)
    _write_history(run_dir, history)  # type: ignore[arg-type]
    return history


@dataclass(frozen=True)
class InferenceSnapshot:
    payload: dict[str, Any]
    model: Any
    sha256: str


def load_snapshot(path: Path) -> InferenceSnapshot:
    _require_torch()
    payload = _checkpoint_payload(path)
    rows, cols = 6, 7
    model = build_four_in_a_row_model(
        str(payload.get("model_kind", MODEL_TINY)),
        rows=rows,
        cols=cols,
        channels=int(payload.get("channels", 64)),
        blocks=int(payload.get("residual_blocks", 4)),
    )
    model.load_state_dict(payload["model_state"])
    model.eval()

    return InferenceSnapshot(payload, model, payload["_sha256"])


def load_four_in_a_row_policy_fn(
    checkpoint_path: str | Path | None = None,
    *,
    checkpoint_dir: str | Path = "checkpoints",
    _snapshot: InferenceSnapshot | None = None,
    temperature: float = 0.0,
) -> Any:
    """Load a checkpoint and return an ``RLAgent`` tensor policy callable."""
    snapshot = _snapshot or load_snapshot(
        Path(checkpoint_path)
        if checkpoint_path is not None
        else latest_checkpoint_path(checkpoint_dir)
    )
    model = snapshot.model
    rows, cols = 6, 7

    def _policy(observation_tensor: Sequence[float], legal_mask: Sequence[int]) -> int:
        planes = planes_from_observation_tensor(observation_tensor, rows, cols)
        x = torch.tensor([planes], dtype=torch.float32)
        mask = torch.tensor(list(legal_mask), dtype=torch.bool)
        with torch.no_grad():
            logits, _ = model(x)
            logits = logits[0]
            logits = logits.masked_fill(~mask, -1e9)
            if temperature <= 0:
                return int(torch.argmax(logits).item())
            probs = torch.softmax(logits / max(temperature, 1e-6), dim=0)
            return int(torch.multinomial(probs, num_samples=1).item())

    return _policy


def load_four_in_a_row_policy_value_fn(
    checkpoint_path: str | Path | None = None,
    *,
    checkpoint_dir: str | Path = "checkpoints",
    _snapshot: InferenceSnapshot | None = None,
) -> Any:
    """Load a checkpoint and return ``(policy_probs, value)`` inference."""
    snapshot = _snapshot or load_snapshot(
        Path(checkpoint_path)
        if checkpoint_path is not None
        else latest_checkpoint_path(checkpoint_dir)
    )
    model = snapshot.model
    rows, cols = 6, 7

    def _infer(
        observation_tensor: Sequence[float],
        legal_mask: Sequence[int],
    ) -> tuple[list[float], float]:
        planes = planes_from_observation_tensor(observation_tensor, rows, cols)
        x = torch.tensor([planes], dtype=torch.float32)
        mask = torch.tensor(list(legal_mask), dtype=torch.bool)
        with torch.no_grad():
            logits, value = model(x)
            masked = logits[0].masked_fill(~mask, -1e9)
            probs = torch.softmax(masked, dim=0)
        return [float(v) for v in probs.tolist()], float(value.item())

    return _infer


def load_four_in_a_row_state_policy_fn(
    checkpoint_path: str | Path | None = None,
    *,
    checkpoint_dir: str | Path = "checkpoints",
    _snapshot: InferenceSnapshot | None = None,
    policy_weight: float = 0.10,
) -> Any:
    """Load a checkpoint and return a game/state pure-neural selector.

    The selector is still "pure RL": it uses only the trained policy/value
    network and legal apply/undo. It does not call heuristics, forced-action
    guards, AlphaBeta, or MCTS. For each legal move it evaluates the child
    state from the next player's perspective and negates that value back to
    the acting player; a small root policy log-probability term breaks ties
    and preserves learned priors.
    """
    snapshot = _snapshot or load_snapshot(
        Path(checkpoint_path)
        if checkpoint_path is not None
        else latest_checkpoint_path(checkpoint_dir)
    )
    model = snapshot.model
    rows, cols = 6, 7

    def _selector(game: FourInARowGame, state: FourInARowState) -> int | None:
        if (state.rows, state.cols) != (rows, cols) or state.connect != 4:
            raise ValueError("Checkpoint board shape or connect length does not match policy state")
        legal = game.legal_actions(state)
        if not legal:
            return None
        player_id = game.current_player(state)
        root_planes = encode_state_planes(state, player_id)
        root_x = torch.tensor([root_planes], dtype=torch.float32)
        root_mask = torch.tensor(game.legal_actions_mask(state), dtype=torch.bool)
        with torch.no_grad():
            root_logits, _ = model(root_x)
            root_logits = root_logits[0].masked_fill(~root_mask, -1e9)
            log_probs = torch.log_softmax(root_logits, dim=0)

        best_action = legal[0]
        best_score = -float("inf")
        for action in legal:
            undo = game.apply_action(state, action)
            try:
                if game.is_terminal(state):
                    value = 2.0 * game.rewards(state).get(player_id, 0.5) - 1.0
                else:
                    next_player = game.current_player(state)
                    child_planes = encode_state_planes(state, next_player)
                    child_x = torch.tensor([child_planes], dtype=torch.float32)
                    with torch.no_grad():
                        _, child_value = model(child_x)
                    value = -float(child_value.item())
            finally:
                game.undo_action(state, undo)

            score = value + policy_weight * float(log_probs[action].item())
            if score > best_score:
                best_score = score
                best_action = action
        return best_action

    return _selector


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


def _train_search_epoch(
    model: Any,
    optimizer: Any,
    examples: list[TrainingExample],
    config: FourInARowSearchTrainingConfig,
    rng: random.Random,
) -> dict[str, float]:
    losses: list[float] = []
    policy_losses: list[float] = []
    hard_policy_losses: list[float] = []
    value_losses: list[float] = []
    indices = list(range(len(examples)))
    rng.shuffle(indices)

    for start in range(0, len(indices), config.batch_size):
        batch = [examples[i] for i in indices[start : start + config.batch_size]]
        x = torch.tensor([ex.planes for ex in batch], dtype=torch.float32)
        target_policy = torch.tensor([ex.policy for ex in batch], dtype=torch.float32)
        target_value = torch.tensor([ex.value for ex in batch], dtype=torch.float32)
        weights = _sample_weight_tensor(batch)

        logits, values = model(x)
        legal = _legal_mask_tensor(batch)
        logits = logits.masked_fill(~legal, -1e9)
        policy_per_item = -(target_policy * F.log_softmax(logits, dim=1)).sum(dim=1)
        target_actions = torch.argmax(target_policy, dim=1)
        hard_policy_per_item = F.cross_entropy(
            logits,
            target_actions,
            reduction="none",
        )
        value_per_item = F.mse_loss(values, target_value, reduction="none")
        policy_loss = _weighted_mean(policy_per_item, weights)
        hard_policy_loss = _weighted_mean(hard_policy_per_item, weights)
        value_loss = _weighted_mean(
            value_per_item,
            weights * torch.tensor([ex.value_weight for ex in batch], dtype=torch.float32),
        )
        loss = (
            policy_loss
            + config.hard_policy_loss_weight * hard_policy_loss
            + config.value_loss_weight * value_loss
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(float(loss.item()))
        policy_losses.append(float(policy_loss.item()))
        hard_policy_losses.append(float(hard_policy_loss.item()))
        value_losses.append(float(value_loss.item()))

    return {
        "loss": sum(losses) / len(losses),
        "policy_loss": sum(policy_losses) / len(policy_losses),
        "hard_policy_loss": sum(hard_policy_losses) / len(hard_policy_losses),
        "value_loss": sum(value_losses) / len(value_losses),
        "examples": float(len(examples)),
    }


def _split_raw_search_examples(
    examples: list[SearchDataExample],
    *,
    rng: random.Random,
    validation_fraction: float,
) -> tuple[list[SearchDataExample], list[SearchDataExample]]:
    return split_positions(examples, fraction=validation_fraction, salt=str(rng.random()))


def _evaluate_search_dataset(
    model: Any,
    examples: list[TrainingExample],
) -> dict[str, float]:
    if not examples:
        return {}
    model.eval()
    losses: list[float] = []
    value_losses: list[float] = []
    top1 = 0
    top3 = 0
    value_abs_errors: list[float] = []
    with torch.no_grad():
        for start in range(0, len(examples), 512):
            batch = examples[start : start + 512]
            x = torch.tensor([ex.planes for ex in batch], dtype=torch.float32)
            target_policy = torch.tensor([ex.policy for ex in batch], dtype=torch.float32)
            target_value = torch.tensor([ex.value for ex in batch], dtype=torch.float32)
            logits, values = model(x)
            legal = _legal_mask_tensor(batch)
            masked_logits = logits.masked_fill(~legal, -1e9)
            policy_loss = -(target_policy * F.log_softmax(masked_logits, dim=1)).sum(dim=1)
            value_loss = F.mse_loss(values, target_value, reduction="none")
            supervised = torch.tensor([ex.value_weight > 0 for ex in batch])
            losses.extend(policy_loss.tolist())
            value_losses.extend(value_loss[supervised].tolist())
            target_actions = torch.argmax(target_policy, dim=1)
            predicted = torch.argmax(masked_logits, dim=1)
            top1 += int((predicted == target_actions).sum().item())
            # Stable descending order matches evaluation: lower action ID wins ties.
            topk = torch.argsort(masked_logits, dim=1, descending=True, stable=True)[:, :3]
            top3 += int((topk == target_actions.unsqueeze(1)).any(dim=1).sum().item())
            value_abs_errors.extend(torch.abs(values - target_value)[supervised].tolist())
    model.train()
    total = len(examples)
    return {
        "val_examples": float(total),
        "val_loss": sum(losses) / total
        + (sum(value_losses) / len(value_losses) if value_losses else 0.0),
        "val_value_examples": float(len(value_losses)),
        **(
            {
                "val_value_loss": sum(value_losses) / len(value_losses),
                "val_value_mae": sum(value_abs_errors) / len(value_losses),
            }
            if value_losses
            else {}
        ),
        "val_policy_top1": top1 / total,
        "val_policy_top3": top3 / total,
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


def _legal_mask_tensor(batch: list[TrainingExample]) -> Any:
    masks: list[list[bool]] = []
    for example in batch:
        if example.legal_mask is not None:
            masks.append([bool(v) for v in example.legal_mask])
        else:
            masks.append([prob > 0.0 for prob in example.policy])
    return torch.tensor(masks, dtype=torch.bool)


def _sample_weight_tensor(batch: list[TrainingExample]) -> Any:
    weights = [max(0.0, float(ex.sample_weight)) for ex in batch]
    if not any(weight > 0.0 for weight in weights):
        weights = [1.0 for _ in batch]
    return torch.tensor(weights, dtype=torch.float32)


def _weighted_mean(values: Any, weights: Any) -> Any:
    total = torch.clamp(weights.sum(), min=1e-6)
    return (values * weights).sum() / total


def _append_game_summaries(
    path: Path,
    iteration: int,
    source: str,
    games: Iterable[dict[str, Any]],
) -> None:
    with path.open("a", encoding="utf-8") as f:
        for game in games:
            f.write(json.dumps({"iteration": iteration, "source": source, **game}) + "\n")


def _save_checkpoint(
    run_dir: Path,
    model: Any,
    optimizer: Any,
    game: FourInARowGame,
    iteration: int,
    history: list[dict[str, Any]],
    *,
    config: FourInARowSearchTrainingConfig | None = None,
    filename: str | None = None,
) -> None:
    model_kind = MODEL_TINY if config is None else config.model_kind
    train_keys = getattr(model, "training_position_keys", [])
    validation_keys = getattr(model, "validation_position_keys", [])
    payload = {
        "learning_schema": learning_schema("four_in_a_row"),
        "model_state": model.state_dict(),
        "partition_schema": "model_inputs.v4",
        "training_position_keys": train_keys,
        "validation_position_keys": validation_keys,
        "training_group_count": len(train_keys),
        "validation_group_count": len(validation_keys),
        "training_dataset_sha256": getattr(model, "training_dataset_sha256", None),
        "validation_dataset_sha256": getattr(model, "validation_dataset_sha256", None),
        "training_configuration": asdict(config) if config is not None else None,
        "training_group_manifest": hashlib.sha256(json.dumps(train_keys).encode()).hexdigest(),
        "validation_group_manifest": hashlib.sha256(
            json.dumps(validation_keys).encode()
        ).hexdigest(),
        "evaluation_metrics_version": 3,
        "actor_inputs_verified": bool(
            getattr(model, "training_lineage_verified", False)
            and getattr(model, "validation_lineage_verified", False)
        ),
        "final_holdout_manifest": final_digest(),
        "validation_lineage_verified": bool(getattr(model, "validation_lineage_verified", False)),
        "training_lineage_verified": bool(getattr(model, "training_lineage_verified", False)),
        "value_supervision_verified": bool(getattr(model, "value_supervision_verified", False)),
        "optimizer_state": optimizer.state_dict(),
        "rows": 6,
        "cols": game.num_distinct_actions,
        "connect": 4,
        "iteration": iteration,
        "history": history,
        "model_kind": model_kind,
        "channels": 64 if config is None else config.channels,
        "residual_blocks": 4 if config is None else config.residual_blocks,
        "hard_policy_loss_weight": (0.0 if config is None else config.hard_policy_loss_weight),
    }
    if filename is None:
        torch.save(payload, run_dir / f"checkpoint_iter_{iteration:04d}.pt")
        torch.save(payload, run_dir / "latest.pt")
    else:
        torch.save(payload, run_dir / filename)


def _checkpoint_payload(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"RL checkpoint not found: {path}")
    import io

    data = path.read_bytes()
    payload = torch.load(io.BytesIO(data), map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("RL checkpoint must contain a dictionary payload")
    validate_learning_schema(payload.get("learning_schema", {}), "four_in_a_row", allow_legacy=True)
    if (payload.get("rows", 6), payload.get("cols", 7), payload.get("connect", 4)) != (6, 7, 4):
        raise ValueError("Unsupported checkpoint board shape/connect; expected 6x7 connect 4")
    payload["_sha256"] = hashlib.sha256(data).hexdigest()
    return payload


def _load_checkpoint(
    payload: dict[str, Any],
    model: Any,
    optimizer: Any,
) -> tuple[list[dict[str, Any]], int]:
    model.load_state_dict(payload["model_state"])
    if "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
    history = list(payload.get("history", []))
    iteration = int(payload.get("iteration", len(history)))
    return history, iteration


def _write_history(run_dir: Path, history: list[dict[str, Any]]) -> None:
    (run_dir / "history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required for 4-in-a-row RL. Install with: pip install -e .[rl]"
        )
