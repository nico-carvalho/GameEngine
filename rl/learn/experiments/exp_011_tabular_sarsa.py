"""Experiment 2: SARSA and Expected SARSA on tiny 4IR boards."""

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
from rl.learn.tabular.q_learning import TabularQAgent
from rl.learn.tabular.sarsa import TabularSarsaConfig, train_expected_sarsa, train_sarsa


@dataclass(frozen=True)
class TabularSarsaExperimentConfig:
    training: TabularSarsaConfig = TabularSarsaConfig()
    expected: bool = False
    eval_games: int = 0
    score_baselines: tuple[str, ...] = DEFAULT_SCORE_BASELINES
    output_path: str | None = None


def run(config: TabularSarsaExperimentConfig | None = None) -> dict[str, Any]:
    cfg = config or TabularSarsaExperimentConfig()
    summary = train_expected_sarsa(cfg.training) if cfg.expected else train_sarsa(cfg.training)
    report = {
        "experiment": "exp_011_tabular_sarsa",
        "model_key": summary.model_key,
        "expected": cfg.expected,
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
            lambda: TabularQAgent(summary.q_table, label=summary.model_key),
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
    parser = argparse.ArgumentParser(description="Run SARSA or Expected SARSA on tiny 4IR.")
    parser.add_argument("--expected", action="store_true")
    parser.add_argument("--episodes", type=int, default=250)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--connect", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.30)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--eval-games", type=int, default=0)
    parser.add_argument("--score-baselines", default="random,heuristic")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    model_key = "expected_sarsa_tabular_4x4" if args.expected else "sarsa_tabular_4x4"
    print(
        json.dumps(
            run(
                TabularSarsaExperimentConfig(
                    training=TabularSarsaConfig(
                        model_key=model_key,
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
                    expected=args.expected,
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
