"""Dataset preparation, reweighting and JSONL output."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from rl.games.four_in_a_row.augmentation import mirror_training_example
from rl.games.four_in_a_row.encoding import (
    PreparedDataset,
    TrainingExample,
    _convert_validated,
)
from rl.games.four_in_a_row.tactics import (
    is_tactical_training_example,
    with_tactical_policy_target,
)
from rl.provenance import validate_learning_examples
from rl.search_data import SearchDataExample, read_search_data


def load_training_data(path: str | Path) -> tuple[list[SearchDataExample], bool]:
    """Run the same schema and frozen holdout checks with or without Torch."""
    from rl.dataset_split import require_disjoint
    from rl.final_holdout import final_examples

    rows = read_search_data(path)
    if not rows:
        raise ValueError("Search dataset is empty")
    verified = validate_learning_examples(rows, "four_in_a_row")
    require_disjoint(rows, final_examples())
    return rows, verified


def prepare_search_training_examples(
    examples: list[SearchDataExample],
    *,
    mirror_augment: bool,
    tactical_oversample: int,
    tactical_target_override: bool,
) -> PreparedDataset:
    validate_learning_examples(examples, "four_in_a_row")
    prepared: list[TrainingExample] = []
    tactical_count = 0
    for example in examples:
        converted = _convert_validated(example)
        variants = [converted]
        if mirror_augment:
            variants.append(mirror_training_example(converted))
        for variant in variants:
            if tactical_target_override:
                variant = with_tactical_policy_target(variant)
            if variant.legal_mask is None or any(
                p and not legal for p, legal in zip(variant.policy, variant.legal_mask, strict=True)
            ):
                raise ValueError(f"turn {example.turn}: illegal transformed target")
            is_tactical = is_tactical_training_example(variant)
            if is_tactical:
                tactical_count += 1
            if tactical_oversample > 0 and is_tactical:
                variant = TrainingExample(
                    planes=variant.planes,
                    policy=variant.policy,
                    value=variant.value,
                    legal_mask=variant.legal_mask,
                    sample_weight=variant.sample_weight * (1.0 + tactical_oversample),
                    value_weight=variant.value_weight,
                )
            prepared.append(variant)
    return PreparedDataset(
        examples=prepared,
        raw_examples=len(examples),
        tactical_examples=tactical_count,
    )


def load_prepared_search_dataset(
    path: str | Path,
    *,
    mirror_augment: bool,
    tactical_oversample: int,
    tactical_target_override: bool,
) -> PreparedDataset:
    return prepare_search_training_examples(
        read_search_data(path),
        mirror_augment=mirror_augment,
        tactical_oversample=tactical_oversample,
        tactical_target_override=tactical_target_override,
    )


def write_search_examples(path: str | Path, examples: list[SearchDataExample]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(asdict(example), separators=(",", ":")) + "\n")
