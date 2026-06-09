"""Experiment 11: AlphaZero-style self-play data generation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from rl.learn.alphazero.self_play import SelfPlayConfig
from rl.learn.alphazero.train import AlphaZeroIterationConfig, run_alpha_zero_iteration


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one AlphaZero-style self-play data pass.")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cols", type=int, default=7)
    parser.add_argument("--connect", type=int, default=4)
    parser.add_argument("--mcts-iterations", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    summary = run_alpha_zero_iteration(
        AlphaZeroIterationConfig(
            self_play=SelfPlayConfig(
                games=args.games,
                rows=args.rows,
                cols=args.cols,
                connect=args.connect,
                mcts_iterations=args.mcts_iterations,
                temperature=args.temperature,
                seed=args.seed,
            ),
            output_path=args.output,
        )
    )
    print(json.dumps(asdict(summary), indent=2))


if __name__ == "__main__":
    main()
