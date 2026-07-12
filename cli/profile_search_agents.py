"""Full-game cProfile matrix for Random vs search/model agents.

This CLI parses profiler flags and writes artifacts. The reusable profiling
logic lives in ``experiments.search_profile_runner``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cli.argparse_common import add_logging_args, add_seed_arg, configure_from_args
from experiments.search_benchmarking import (
    MATRIX_PROFILES,
    PROFILE_MODEL_KEYS,
    TOURNAMENT_SEARCH_PROFILE,
    search_model_keys,
)
from experiments.search_profile_runner import (
    ProfileEntry,
    ProfileRun,
    print_profile_run,
    profile_random_vs_model,
    profile_run_to_jsonable,
)
from games.registry import get_game_keys

MODEL_KEYS = PROFILE_MODEL_KEYS
PROFILE_CHOICES = {
    **MATRIX_PROFILES,
    "tournament": TOURNAMENT_SEARCH_PROFILE,
}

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
    parser.add_argument("--output-json", type=Path, default=None)
    add_seed_arg(parser, default=42)
    add_logging_args(parser)
    args = parser.parse_args()
    configure_from_args(args)

    all_runs: list[ProfileRun] = []
    profile = PROFILE_CHOICES[args.profile]
    for game_index, game_key in enumerate(args.games):
        for model_index, model_key in enumerate(args.models):
            seed = int(args.seed) * 1000 + game_index * 100 + model_index
            run = profile_random_vs_model(
                game_key=game_key,
                model_key=model_key,
                seed=seed,
                top=args.top,
                profile=profile,
                max_model_moves=args.max_model_moves,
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
