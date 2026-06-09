"""Experiment 3: feature-based linear Q-learning on 4IR."""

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
from rl.learn.linear.q_linear import LinearQAgent, LinearQConfig, train_linear_q


@dataclass(frozen=True)
class LinearQExperimentConfig:
    training: LinearQConfig = LinearQConfig()
    eval_games: int = 0
    score_baselines: tuple[str, ...] = DEFAULT_SCORE_BASELINES
    output_path: str | None = None


def run(config: LinearQExperimentConfig | None = None) -> dict[str, Any]:
    cfg = config or LinearQExperimentConfig()
    summary = train_linear_q(cfg.training)
    report = {
        "experiment": "exp_015_linear_q",
        "model_key": summary.model_key,
        "episodes": summary.episodes,
        "avg_value_player0": summary.avg_value_player0,
        "weights": summary.weights,
        "metadata": with_learning_ladder_integrity(
            summary.metadata,
            strict_matches=cfg.eval_games > 0,
        ),
    }
    if cfg.eval_games > 0:
        report["scores"] = score_agent_against_baselines(
            lambda: LinearQAgent(summary.model),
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
    parser = argparse.ArgumentParser(description="Run linear Q-learning on 4IR.")
    parser.add_argument("--episodes", type=int, default=250)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cols", type=int, default=7)
    parser.add_argument("--connect", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.02)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=0.40)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--eval-games", type=int, default=0)
    parser.add_argument("--score-baselines", default="random,heuristic")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                LinearQExperimentConfig(
                    training=LinearQConfig(
                        episodes=args.episodes,
                        rows=args.rows,
                        cols=args.cols,
                        connect=args.connect,
                        alpha=args.alpha,
                        gamma=args.gamma,
                        epsilon_start=args.epsilon_start,
                        epsilon_end=args.epsilon_end,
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
