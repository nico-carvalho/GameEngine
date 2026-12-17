"""Full-game cProfile matrix for Random vs search/model agents.

This CLI parses profiler flags and writes artifacts. The reusable profiling
logic lives in ``experiments.search_profile_runner``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from cli.argparse_common import add_logging_args, add_seed_arg, configure_from_args
from experiments.search_benchmarking import (
    PROFILE_MODEL_KEYS,
    SEARCH_PROFILES,
    collect_benchmark_provenance,
    search_model_keys,
)
from experiments.search_profile_runner import (
    ProfileEntry,
    ProfileRun,
    print_profile_run,
    profile_random_vs_model,
    profile_run_to_jsonable,
    validate_profile_settings,
)
from games.registry import get_game_keys

MODEL_KEYS = PROFILE_MODEL_KEYS
PROFILE_CHOICES = SEARCH_PROFILES

# Backward-compatible names used by tests and old ad hoc scripts.
_profile_one = profile_random_vs_model
_print_run = print_profile_run
_as_jsonable = profile_run_to_jsonable


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile Random vs search agents")
    parser.add_argument(
        "--games",
        nargs="+",
        default=list(get_game_keys()),
        choices=list(get_game_keys()),
        help="Game keys to profile.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_KEYS),
        choices=list(search_model_keys()),
        help="Model/agent keys to profile against Random.",
    )
    parser.add_argument(
        "--profile",
        choices=list(PROFILE_CHOICES),
        default="tournament",
        help="Search budget profile to use for model construction.",
    )
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--display-top", type=int, default=12)
    parser.add_argument(
        "--max-model-moves",
        type=int,
        default=None,
        help="Stop each profile after this many model decisions.",
    )
    parser.add_argument("--pimc-worlds", type=int)
    parser.add_argument(
        "--reuse-tree",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override the profile's MCTS tree reuse where the game permits it.",
    )
    parser.add_argument("--num-players", type=int, default=None)
    parser.add_argument(
        "--alphabeta-time-limit-sec",
        type=float,
        default=None,
        help="Cooperative per-inner-search AlphaBeta limit; outer worlds multiply cost.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    add_seed_arg(parser, default=42)
    add_logging_args(parser)
    args = parser.parse_args()
    configure_from_args(args)

    all_runs: list[ProfileRun] = []
    try:
        profile = replace(
            PROFILE_CHOICES[args.profile], alphabeta_time_limit_sec=args.alphabeta_time_limit_sec
        )
        if args.reuse_tree is not None:
            profile = replace(profile, reuse_tree=args.reuse_tree)
        for game_key in args.games:
            validate_profile_settings(
                game_key, args.num_players, 1 if args.pimc_worlds is None else args.pimc_worlds
            )
        if args.max_model_moves is not None and args.max_model_moves < 1:
            raise ValueError("max_model_moves must be >= 1")
    except ValueError as exc:
        parser.error(str(exc))
    provenance = collect_benchmark_provenance()
    for game_key in args.games:
        for model_key in args.models:
            seed = int(args.seed)
            try:
                run = profile_random_vs_model(
                    game_key=game_key,
                    model_key=model_key,
                    seed=seed,
                    top=args.top,
                    profile=profile,
                    max_model_moves=args.max_model_moves,
                    pimc_worlds=args.pimc_worlds,
                    num_players=args.num_players,
                    provenance=provenance,
                )
            except Exception as exc:
                run = ProfileRun(
                    game_key,
                    model_key,
                    model_key,
                    seed,
                    "error",
                    0.0,
                    0.0,
                    error=repr(exc),
                    metadata={
                        "schema": "search-profile-v2",
                        "provenance": provenance,
                        "termination_reason": "construction_error",
                    },
                )
            all_runs.append(run)
            print_profile_run(run, min(args.display_top, args.top))

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps([profile_run_to_jsonable(run) for run in all_runs], indent=2),
            encoding="utf-8",
        )
        print(f"\nWrote JSON profile summary: {args.output_json}")

    if any(run.status == "error" for run in all_runs):
        raise SystemExit(1)


__all__ = [
    "MODEL_KEYS",
    "PROFILE_CHOICES",
    "ProfileEntry",
    "ProfileRun",
    "_as_jsonable",
    "_print_run",
    "_profile_one",
    "main",
]


if __name__ == "__main__":
    main()
