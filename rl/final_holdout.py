"""Frozen final 4IR positions, reserved from training and checkpoint selection."""

from __future__ import annotations

import hashlib
from pathlib import Path

from rl.search_data import SearchDataExample, read_search_data

FINAL_PATH = Path(__file__).parent / "data/four_in_a_row_final_v1.jsonl"


def final_examples(count: int = 32) -> list[SearchDataExample]:
    examples = read_search_data(FINAL_PATH)
    if not 0 <= count <= len(examples):
        raise ValueError("Requested final holdout exceeds the frozen 32-position corpus")
    return examples[:count]


def final_digest() -> str:
    return hashlib.sha256(FINAL_PATH.read_bytes()).hexdigest()
