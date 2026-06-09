"""One-iteration AlphaZero-style self-play data generation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rl.learn.alphazero.mcts import ValueFn
from rl.learn.alphazero.self_play import SelfPlayConfig, SelfPlayExample, generate_self_play
from rl.learn.common.metrics import with_learning_ladder_integrity


@dataclass(frozen=True)
class AlphaZeroIterationConfig:
    self_play: SelfPlayConfig = SelfPlayConfig()
    output_path: str | None = None
    model_key: str = "az_selfplay_v1"


@dataclass(frozen=True)
class AlphaZeroIterationSummary:
    model_key: str
    examples: int
    output_path: str | None
    metadata: dict[str, Any]


def run_alpha_zero_iteration(
    config: AlphaZeroIterationConfig | None = None,
    *,
    value_fn: ValueFn | None = None,
) -> AlphaZeroIterationSummary:
    cfg = config or AlphaZeroIterationConfig()
    examples = generate_self_play(cfg.self_play, value_fn=value_fn)
    if cfg.output_path is not None:
        write_self_play_dataset(cfg.output_path, examples)
    return AlphaZeroIterationSummary(
        model_key=cfg.model_key,
        examples=len(examples),
        output_path=cfg.output_path,
        metadata={
            "games": cfg.self_play.games,
            "mcts_iterations": cfg.self_play.mcts_iterations,
            "temperature": cfg.self_play.temperature,
        }
        | with_learning_ladder_integrity(strict_matches=False),
    )


def write_self_play_dataset(path: str | Path, examples: list[SelfPlayExample]) -> int:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(asdict(example), separators=(",", ":")) + "\n")
    return len(examples)
