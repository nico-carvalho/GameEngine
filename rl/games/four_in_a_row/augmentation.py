"""Reflect policy, board and mask together after splitting."""

from __future__ import annotations

from rl.games.four_in_a_row.encoding import (
    TrainingExample,
)


def mirror_training_example(example: TrainingExample) -> TrainingExample:
    return TrainingExample(
        planes=[[list(reversed(row)) for row in plane] for plane in example.planes],
        policy=list(reversed(example.policy)),
        value=example.value,
        legal_mask=(list(reversed(example.legal_mask)) if example.legal_mask is not None else None),
        sample_weight=example.sample_weight,
        value_weight=example.value_weight,
    )
