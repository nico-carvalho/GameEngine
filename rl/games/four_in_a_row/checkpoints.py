"""Checkpoint schema, validation, serialization and history."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypedDict

from games.four_in_a_row.game import FourInARowGame
from rl.final_holdout import final_digest
from rl.games.four_in_a_row.config import (
    FourInARowSearchTrainingConfig,
)
from rl.games.four_in_a_row.models import MODEL_TINY
from rl.provenance import (
    LearningIdentity,
    learning_schema,
    validate_learning_schema,
)
from rl.torch_backend import torch


class FourInARowCheckpoint(TypedDict):
    learning_schema: LearningIdentity
    model_state: dict[str, Any]
    partition_schema: str
    training_position_keys: list[str]
    validation_position_keys: list[str]
    training_group_count: int
    validation_group_count: int
    training_dataset_sha256: str | None
    validation_dataset_sha256: str | None
    training_configuration: dict[str, Any] | None
    training_group_manifest: str
    validation_group_manifest: str
    evaluation_metrics_version: int
    actor_inputs_verified: bool
    final_holdout_manifest: str
    validation_lineage_verified: bool
    training_lineage_verified: bool
    value_supervision_verified: bool
    optimizer_state: dict[str, Any]
    rows: int
    cols: int
    connect: int
    iteration: int
    history: list[dict[str, Any]]
    model_kind: str
    channels: int
    residual_blocks: int
    hard_policy_loss_weight: float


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
    payload: FourInARowCheckpoint = {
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
