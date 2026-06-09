"""Experiment 9: plain MCTS self-play visit-target generation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agents.mcts_agent import MCTSAgent
from rl.learn.alphazero.self_play import SelfPlayConfig, generate_self_play
from rl.learn.common.metrics import (
    DEFAULT_SCORE_BASELINES,
    score_agent_against_baselines,
    with_learning_ladder_integrity,
)


@dataclass(frozen=True)
class MCTSExperimentConfig:
    self_play: SelfPlayConfig = SelfPlayConfig(games=1, mcts_iterations=32)
    eval_games: int = 0
    score_baselines: tuple[str, ...] = DEFAULT_SCORE_BASELINES
    output_path: str | None = None


def run(config: MCTSExperimentConfig | None = None) -> dict[str, Any]:
    cfg = config or MCTSExperimentConfig()
    examples = generate_self_play(cfg.self_play)
    report = {
        "experiment": "exp_039_mcts",
        "examples": len(examples),
        "self_play": asdict(cfg.self_play),
        "metadata": with_learning_ladder_integrity(
            strict_matches=cfg.eval_games > 0,
        ),
    }
    if cfg.eval_games > 0:
        report["scores"] = score_agent_against_baselines(
            lambda: MCTSAgent(
                iterations=cfg.self_play.mcts_iterations,
                seed=cfg.self_play.seed,
                label="mcts_course",
            ),
            rows=cfg.self_play.rows,
            cols=cfg.self_play.cols,
            connect=cfg.self_play.connect,
            baseline_keys=cfg.score_baselines,
            games_per_pair=cfg.eval_games,
            seed=cfg.self_play.seed,
        )
    if cfg.output_path is not None:
        path = Path(cfg.output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate plain-MCTS 4IR visit targets.")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cols", type=int, default=7)
    parser.add_argument("--connect", type=int, default=4)
    parser.add_argument("--mcts-iterations", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--eval-games", type=int, default=0)
    parser.add_argument("--score-baselines", default="random,heuristic")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                MCTSExperimentConfig(
                    self_play=SelfPlayConfig(
                        games=args.games,
                        rows=args.rows,
                        cols=args.cols,
                        connect=args.connect,
                        mcts_iterations=args.mcts_iterations,
                        temperature=args.temperature,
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
