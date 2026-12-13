"""Experiment 3: audit search-supervised RL datasets."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from rl.provenance import (
    file_sha256,
    load_dataset_provenance,
    load_promotion_provenance,
    promotion_provenance_errors,
    provenance_path,
)
from rl.search_data import SearchDataExample, read_search_data


@dataclass(frozen=True)
class DatasetAuditConfig:
    dataset_path: str
    require_provenance: bool = False
    output_path: str | None = None


def run(config: DatasetAuditConfig) -> dict[str, Any]:
    report = audit_dataset(
        config.dataset_path,
        require_provenance=config.require_provenance,
    )
    if config.output_path is not None:
        path = Path(config.output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def audit_dataset(
    dataset_path: str | Path,
    *,
    require_provenance: bool = False,
) -> dict[str, Any]:
    """Return educational quality metrics for a search-data JSONL dataset."""

    path = Path(dataset_path)
    examples = read_search_data(path)
    dataset_sha = file_sha256(path)
    sidecar_path = provenance_path(path)
    provenance, provenance_errors = load_dataset_provenance(
        path,
        require=require_provenance,
    )
    promotion_errors = promotion_provenance_errors(provenance)
    if provenance is not None and not provenance_errors and not promotion_errors:
        try:
            load_promotion_provenance(path, purpose="dataset audit")
        except ValueError as exc:
            promotion_errors.append(str(exc))
    if require_provenance and (provenance_errors or promotion_errors):
        raise ValueError("; ".join(provenance_errors + promotion_errors))

    tag_counts: Counter[str] = Counter()
    teacher_label_counts: Counter[str] = Counter()
    target_source_counts: Counter[str] = Counter()
    selected_action_counts: Counter[str] = Counter()
    entropies: list[float] = []
    spreads: list[float] = []
    spread_buckets: Counter[str] = Counter()
    sample_weights: list[float] = []
    value_targets: list[float] = []

    for example in examples:
        metadata = dict(example.metadata or {})
        tags = metadata.get("tags") or []
        if isinstance(tags, str):
            tags = [tags]
        tag_counts.update(str(tag) for tag in tags)
        teacher_label_counts[str(metadata.get("teacher_label_integrity", "missing"))] += 1
        target_source_counts[str(metadata.get("target_source", "missing"))] += 1
        selected_action_counts[_selected_action_status(example)] += 1
        entropies.append(_policy_entropy(example.policy_target))
        sample_weights.append(float(example.sample_weight))
        value_targets.append(float(example.value_target))
        spread = _action_value_spread(example.action_values)
        if spread is None:
            spread_buckets["missing"] += 1
        else:
            spreads.append(spread)
            spread_buckets[_spread_bucket(spread)] += 1

    report = {
        "experiment": "exp_003_dataset_audit",
        "dataset": str(path),
        "example_count": len(examples),
        "dataset_sha256": dataset_sha,
        "provenance_path": str(sidecar_path),
        "provenance_present": provenance is not None,
        "provenance_valid": provenance is not None and not provenance_errors,
        "promotion_ready": (
            provenance is not None and not provenance_errors and not promotion_errors
        ),
        "provenance_errors": provenance_errors,
        "provenance_promotion_errors": promotion_errors,
        "provenance": provenance,
        "preparation_flags": {
            "dedupe": _provenance_flag(provenance, "dedupe"),
            "hash_split": _provenance_flag(provenance, "hash_split"),
            "held_out": _provenance_flag(provenance, "held_out"),
            "role": None if provenance is None else provenance.get("role"),
        },
        "teacher_label_integrity": dict(sorted(teacher_label_counts.items())),
        "target_sources": dict(sorted(target_source_counts.items())),
        "selected_action_integrity": dict(sorted(selected_action_counts.items())),
        "policy_entropy": _stats(entropies),
        "action_value_spread": {
            "stats": _stats(spreads),
            "buckets": dict(sorted(spread_buckets.items())),
        },
        "sample_weight": _stats(sample_weights),
        "value_target": _stats(value_targets),
        "tag_counts": dict(sorted(tag_counts.items())),
        "metadata": {
            "scope": "dataset_audit",
            "promotion_eligible": False,
            "reason": (
                "dataset audits teach data quality; promotion uses "
                "cli.score_rl_checkpoint with validated provenance"
            ),
        },
    }
    return report


def _provenance_flag(provenance: dict[str, Any] | None, key: str) -> bool | None:
    if provenance is None:
        return None
    value = provenance.get(key)
    return bool(value) if value is not None else None


def _selected_action_status(example: SearchDataExample) -> str:
    action = example.selected_action
    if action is None:
        return "missing_selected_action"
    if action < 0 or action >= len(example.legal_mask):
        return "selected_action_out_of_bounds"
    if not example.legal_mask[action]:
        return "selected_action_illegal"
    if action >= len(example.policy_target):
        return "selected_action_policy_out_of_bounds"
    return "selected_action_legal"


def _policy_entropy(policy: Iterable[float]) -> float:
    entropy = 0.0
    for prob in policy:
        p = float(prob)
        if p > 0.0:
            entropy -= p * math.log(p)
    return entropy


def _action_value_spread(values: list[float | None] | None) -> float | None:
    if not values:
        return None
    finite = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not finite:
        return None
    return max(finite) - min(finite)


def _spread_bucket(spread: float) -> str:
    if spread < 0.15:
        return "low_lt_0.15"
    if spread < 1.0:
        return "medium_0.15_to_1.0"
    return "high_ge_1.0"


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "max": None,
            "avg": None,
        }
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "avg": mean(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit a search-supervised RL dataset.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--require-provenance", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                DatasetAuditConfig(
                    dataset_path=args.dataset,
                    require_provenance=args.require_provenance,
                    output_path=args.output,
                )
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
