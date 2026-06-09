"""Experiment 1: tiny-board tabular Q-learning."""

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
from rl.learn.tabular.q_learning import TabularQAgent, TabularQConfig, train_q_learning


@dataclass(frozen=True)
class TabularQExperimentConfig:
    training: TabularQConfig = TabularQConfig()
    eval_games: int = 0
    score_baselines: tuple[str, ...] = DEFAULT_SCORE_BASELINES
    output_path: str | None = None


def run(config: TabularQExperimentConfig | None = None) -> dict[str, Any]:
    cfg = config or TabularQExperimentConfig()
    summary = train_q_learning(cfg.training)
    report = {
        "experiment": "exp_010_tabular_q",
        "model_key": summary.model_key,
        "episodes": summary.episodes,
        "unique_states": summary.unique_states,
        "avg_value_player0": summary.avg_value_player0,
        "metadata": with_learning_ladder_integrity(
            summary.metadata,
            strict_matches=cfg.eval_games > 0,
        ),
    }
    if cfg.eval_games > 0:
        report["scores"] = score_agent_against_baselines(
            lambda: TabularQAgent(summary.q_table),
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
    parser = argparse.ArgumentParser(description="Run tiny-board tabular Q-learning.")
    parser.add_argument("--episodes", type=int, default=250)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--connect", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--eval-games", type=int, default=0)
    parser.add_argument("--score-baselines", default="random,heuristic")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                TabularQExperimentConfig(
                    training=TabularQConfig(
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
