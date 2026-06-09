"""
CLI tool: Display experiment log.

Usage:
    python -m cli.show_experiments
    python -m cli.show_experiments --last 10
    python -m cli.show_experiments --game odin
"""

from __future__ import annotations

import argparse

from experiments.logger import ExperimentLogger


def main() -> None:
    parser = argparse.ArgumentParser(description="Display experiment log")
    parser.add_argument("--last", "-n", type=int, default=20, help="Show last N records")
    parser.add_argument("--game", "-g", default=None, help="Filter by game")
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()

    logger = ExperimentLogger(log_dir=args.log_dir)

    if args.game:
        records = logger.load_by_game(args.game)
        print(f"Experiments for {args.game}: {len(records)} records")
        for r in records[-args.last:]:
            print(f"  {r}")
    else:
        print(logger.summary(last_n=args.last))


if __name__ == "__main__":
    main()
