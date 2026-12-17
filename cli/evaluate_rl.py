"""Evaluate RL checkpoints with lightweight policy and tactical metrics."""

from __future__ import annotations

import argparse

from games.registry import get_game_spec
from rl.registry import get_learner, learning_games


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RL checkpoints")
    parser.add_argument("--game", choices=learning_games("evaluation"), default="four_in_a_row")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--dataset", default=None, help="Optional search-data JSONL.")
    parser.add_argument(
        "--tactical-guard",
        action="store_true",
        help="Evaluate the diagnostic tactical-guarded hybrid instead of pure RL.",
    )
    parser.add_argument(
        "--forced-action",
        action="store_true",
        dest="tactical_guard",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()
    operation = get_learner(args.game).evaluation
    if operation is None:
        parser.error("Unsupported evaluation")

    report = operation(
        checkpoint_dir=args.checkpoint_dir,
        dataset_path=args.dataset,
        use_forced_action=args.tactical_guard,
        output_json=args.output_json,
    )

    print(f"\nRL Evaluation: {get_game_spec(args.game).display_name}")
    print(f"Checkpoint: {report.checkpoint_dir}")
    print(
        "Tactical accuracy: "
        f"{report.tactical_accuracy:.1%} "
        f"({report.tactical_passed}/{report.tactical_total})"
    )
    if report.policy_top1 is not None:
        print(f"Policy top-1: {report.policy_top1:.1%}")
        print(f"Policy top-3: {report.policy_top3:.1%}")
        print(f"Dataset examples: {report.dataset_examples}")
    if args.output_json:
        print(f"Output: {args.output_json}")


if __name__ == "__main__":
    main()
