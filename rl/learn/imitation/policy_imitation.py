"""Policy imitation from AlphaBeta/MCTS search data."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from rl.provenance import file_sha256, provenance_path, write_dataset_provenance
from rl.search_data import SearchDataExample, read_search_data


@dataclass(frozen=True)
class PolicyImitationConfig:
    dataset_path: str
    checkpoint_dir: str = "checkpoints"
    epochs: int = 5
    batch_size: int = 128
    learning_rate: float = 1e-3
    seed: int | None = None
    model_key: str = "imit_policy_ab_d4"
    mirror_augment: bool = True
    tactical_oversample: int = 0
    hard_policy_loss_weight: float = 0.0


@dataclass(frozen=True)
class ConfidenceWeightingConfig:
    min_weight: float = 0.25
    max_weight: float = 2.0
    high_spread: float = 1.0
    low_spread: float = 0.15


def train_policy_imitation(config: PolicyImitationConfig) -> list[dict[str, float]]:
    """Train the existing 4IR policy/value net with value loss disabled."""

    from rl.four_in_a_row_cnn import (
        FourInARowSearchTrainingConfig,
        train_four_in_a_row_from_search_data,
    )

    return train_four_in_a_row_from_search_data(
        FourInARowSearchTrainingConfig(
            dataset_path=config.dataset_path,
            epochs=config.epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            value_loss_weight=0.0,
            hard_policy_loss_weight=config.hard_policy_loss_weight,
            checkpoint_dir=config.checkpoint_dir,
            seed=config.seed,
            mirror_augment=config.mirror_augment,
            tactical_oversample=config.tactical_oversample,
        )
    )


def apply_confidence_weights(
    examples: list[SearchDataExample],
    config: ConfidenceWeightingConfig | None = None,
) -> list[SearchDataExample]:
    """Scale sample weights from action-value spread.

    High-spread roots have a clear teacher preference and get stronger policy
    supervision. Low-spread roots are ambiguous and get weaker policy weight.
    """

    cfg = config or ConfidenceWeightingConfig()
    if cfg.min_weight < 0.0 or cfg.max_weight < 0.0:
        raise ValueError("confidence weights must be non-negative")
    if cfg.high_spread < cfg.low_spread:
        raise ValueError("high_spread must be >= low_spread")
    weighted: list[SearchDataExample] = []
    for example in examples:
        base_weight = max(0.0, float(example.sample_weight))
        spread = action_value_spread(example.action_values)
        if spread is None:
            multiplier = 1.0
        elif spread <= cfg.low_spread:
            multiplier = cfg.min_weight
        elif spread >= cfg.high_spread:
            multiplier = cfg.max_weight
        else:
            t = (spread - cfg.low_spread) / max(1e-9, cfg.high_spread - cfg.low_spread)
            multiplier = cfg.min_weight + t * (cfg.max_weight - cfg.min_weight)
        metadata = dict(example.metadata)
        metadata["confidence_spread"] = spread
        metadata["confidence_weight_multiplier"] = multiplier
        weighted.append(
            replace(
                example,
                sample_weight=base_weight * multiplier,
                metadata=metadata,
            )
        )
    return weighted


def write_confidence_weighted_dataset(
    source_path: str | Path,
    output_path: str | Path,
    config: ConfidenceWeightingConfig | None = None,
) -> int:
    cfg = config or ConfidenceWeightingConfig()
    source = Path(source_path)
    examples = apply_confidence_weights(read_search_data(source), cfg)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(asdict(example), separators=(",", ":")) + "\n")
    _write_confidence_weighted_provenance(
        source_path=source,
        output_path=out,
        output_examples=len(examples),
        config=cfg,
    )
    return len(examples)


def action_value_spread(action_values: list[float | None] | None) -> float | None:
    if not action_values:
        return None
    finite = [float(value) for value in action_values if value is not None]
    if not finite:
        return None
    return max(finite) - min(finite)


def _write_confidence_weighted_provenance(
    *,
    source_path: Path,
    output_path: Path,
    output_examples: int,
    config: ConfidenceWeightingConfig,
) -> None:
    source_sidecar_path = provenance_path(source_path)
    source_provenance = None
    if source_sidecar_path.exists():
        source_provenance = json.loads(source_sidecar_path.read_text(encoding="utf-8"))
    payload = {
        "generated_by": (
            "rl.learn.imitation.policy_imitation."
            "write_confidence_weighted_dataset"
        ),
        "role": "train",
        "inputs": [str(source_path)],
        "source_dataset_sha256": file_sha256(source_path),
        "source_provenance_path": (
            str(source_sidecar_path) if source_sidecar_path.exists() else None
        ),
        "source_provenance": source_provenance,
        "output_examples": output_examples,
        "dedupe": False,
        "hash_split": False,
        "split_mode": "derived_train_only",
        "held_out": False,
        "transforms": ["confidence_weighting"],
        "confidence_weighting": asdict(config),
        "promotion_ready": False,
        "promotion_eligible": False,
        "reason": (
            "confidence-weighted derived data is train-only; rebuild "
            "validation data with cli.prepare_rl_dataset --dedupe --hash-split"
        ),
    }
    write_dataset_provenance(output_path, payload)
