"""Supervised search imitation and held-out selection."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

from games.four_in_a_row.game import FourInARowGame
from rl.dataset_split import position_key, require_disjoint, split_positions
from rl.games.four_in_a_row.checkpoints import (
    _save_checkpoint,
    _write_history,
)
from rl.games.four_in_a_row.config import (
    FourInARowSearchTrainingConfig,
)
from rl.games.four_in_a_row.data import load_training_data, prepare_search_training_examples
from rl.games.four_in_a_row.encoding import (
    TrainingExample,
)
from rl.games.four_in_a_row.models import build_four_in_a_row_model
from rl.games.four_in_a_row.optimization import (
    _legal_mask_tensor,
    _require_torch,
    _sample_weight_tensor,
    _weighted_mean,
)
from rl.search_data import SearchDataExample
from rl.torch_backend import F, torch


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

    raw_examples, schema_verified = load_training_data(config.dataset_path)
    raw_train_examples, raw_validation_examples = _split_raw_search_examples(
        raw_examples,
        rng=rng,
        validation_fraction=(
            0.0 if config.validation_dataset_path is not None else config.validation_fraction
        ),
    )

    validation_verified = schema_verified
    if config.validation_dataset_path is not None:
        raw_validation_examples, validation_verified = load_training_data(
            config.validation_dataset_path
        )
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
