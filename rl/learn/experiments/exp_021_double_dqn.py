"""Experiment 5: Double DQN on 4IR."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rl.learn.common.metrics import (
    DEFAULT_SCORE_BASELINES,
    score_agent_against_baselines,
    with_learning_ladder_integrity,
)
from rl.learn.dqn.double_dqn import DoubleDQNConfig, train_double_dqn
from rl.learn.dqn.dqn import DQNAgent


@dataclass(frozen=True)
class DoubleDQNExperimentConfig:
    training: DoubleDQNConfig = DoubleDQNConfig()
    eval_games: int = 0
    score_baselines: tuple[str, ...] = DEFAULT_SCORE_BASELINES
    output_path: str | None = None


def run(config: DoubleDQNExperimentConfig | None = None) -> dict[str, Any]:
    cfg = config or DoubleDQNExperimentConfig()
    summary = train_double_dqn(cfg.training)
    report = {
        "experiment": "exp_021_double_dqn",
        "model_key": summary.model_key,
        "episodes": summary.episodes,
        "completed": summary.completed,
        "truncated": summary.truncated,
        "updates": summary.updates,
        "avg_value_player0": summary.avg_value_player0,
        "avg_loss": summary.avg_loss,
        "metadata": with_learning_ladder_integrity(
            summary.metadata,
            strict_matches=cfg.eval_games > 0,
        ),
    }
    if cfg.eval_games > 0:
        report["scores"] = score_agent_against_baselines(
            lambda: DQNAgent(summary.model, label="double_dqn"),
            rows=cfg.training.rows,
            cols=cfg.training.cols,
            connect=cfg.training.connect,
            baseline_keys=cfg.score_baselines,
            games_per_pair=cfg.eval_games,
            seed=cfg.training.seed,
        )
    if cfg.output_path is not None:
        path = Path(cfg.output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Double DQN on 4IR.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cols", type=int, default=7)
    parser.add_argument("--connect", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--min-replay-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--eval-games", type=int, default=0)
    parser.add_argument("--score-baselines", default="random,heuristic")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                DoubleDQNExperimentConfig(
                    training=DoubleDQNConfig(
                        episodes=args.episodes,
                        rows=args.rows,
                        cols=args.cols,
                        connect=args.connect,
                        batch_size=args.batch_size,
                        min_replay_size=args.min_replay_size,
                        learning_rate=args.learning_rate,
                        seed=args.seed,
                    ),
                    eval_games=args.eval_games,
                    score_baselines=tuple(
                        item.strip() for item in args.score_baselines.split(",") if item.strip()
                    ),
                    output_path=args.output,
                )
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
