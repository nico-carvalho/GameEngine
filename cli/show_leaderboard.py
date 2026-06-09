"""
CLI tool: Display the Elo leaderboard.

Usage:
    python -m cli.show_leaderboard
    python -m cli.show_leaderboard --game odin
"""

from __future__ import annotations

import argparse

from experiments.leaderboard import EloLeaderboard


def main() -> None:
    parser = argparse.ArgumentParser(description="Display Elo leaderboard")
    parser.add_argument("--game", "-g", default=None, help="Filter by game")
    parser.add_argument("--log-dir", default="logs")
    args = parser.parse_args()

    lb = EloLeaderboard(log_dir=args.log_dir)
    print(lb.display(game=args.game))


if __name__ == "__main__":
    main()
