"""Promote a heuristic config to best_model.json when it beats the incumbent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cli.argparse_common import add_game_arg, add_seed_arg
from engine.config_registry import ConfigRegistry
from experiments.heuristic_promotion import promote_heuristic_config_if_better
from experiments.match_metrics import latency_label
from experiments.scoring import SCORING_SUITES
from experiments.search_benchmarking import MATRIX_PROFILES


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote heuristic config")
    add_game_arg(parser)
    parser.add_argument(
        "--version",
        default=None,
        help="Version number to promote; omit to use latest.json.",
    )
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument(
        "--suite",
        choices=list(SCORING_SUITES),
        default="promotion",
    )
    parser.add_argument(
        "--profile",
        choices=list(MATRIX_PROFILES),
        default="default",
    )
    parser.add_argument("--max-turns", type=int, default=10_000)
    parser.add_argument("--pimc-worlds", type=int, default=1)
    parser.add_argument("--output-json", type=Path, default=None)
    add_seed_arg(parser, default=0)
    args = parser.parse_args()

    version = None if args.version is None else int(args.version)
    candidate = ConfigRegistry(base_dir=args.config_dir).load(
        args.game,
        "heuristic",
        version=version,
    )
    result = promote_heuristic_config_if_better(
        game_key=args.game,
        candidate=candidate,
        config_dir=args.config_dir,
        suite_name=args.suite,
        profile_name=args.profile,
        seed=args.seed,
        max_turns=args.max_turns,
        pimc_worlds=args.pimc_worlds,
        output_json=args.output_json,
    )
    payload = result.to_dict()
    print(
        f"Heuristic promotion: {'PROMOTED' if result.promoted else 'kept incumbent'} "
        f"({result.reason})"
    )
    print(f"Candidate version: v{result.candidate_version:03d}")
    if result.previous_best_version is not None:
        print(f"Previous best: v{result.previous_best_version:03d}")
    scorecard = payload["candidate_scorecard"]
    print(
        f"Reward={scorecard['avg_reward']:.3f} "
        f"clean={scorecard['clean_game_rate']:.1%} "
        f"avg={latency_label(scorecard['avg_decision_ms'])} "
        f"p95={latency_label(scorecard['p95_decision_ms'])}"
    )
    if args.output_json is not None:
        print(f"Output: {args.output_json}")
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
