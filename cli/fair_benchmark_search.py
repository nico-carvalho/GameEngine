"""Fair search-agent benchmark.

Runs small head-to-head benchmarks through ``experiments.match_runner`` so
imperfect-information games get the same no-cheating determinization wrapper
used by tournaments and the web UI. This is intended for comparing current
search baselines, not for high-throughput Elo estimation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cli.argparse_common import (
    add_game_arg,
    add_logging_args,
    add_seed_arg,
    configure_from_args,
)
from experiments.search_benchmark_runner import (
    FairAgentMetrics,
    run_benchmark_matrix,
    run_fair_benchmark,
    run_paired_benchmark_matrix,
)
from experiments.search_benchmarking import (
    DIAGNOSTIC_SEARCH_MODEL_KEYS,
    MATRIX_MODEL_KEYS,
    MATRIX_PROFILES,
)
from games.registry import get_game_keys


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair benchmark for search agents")
    add_game_arg(parser, required=False)
    parser.add_argument(
        "--matchup",
        choices=["mcts", "alphabeta", "all"],
        default="all",
        help="Which pair to benchmark.",
    )
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Run Random-vs-model matrix across games/models/profiles.",
    )
    parser.add_argument(
        "--paired-matrix",
        action="store_true",
        help="Run paired, seat-swapped model-vs-model matrix.",
    )
    parser.add_argument(
        "--matrix-games",
        nargs="+",
        default=["all"],
        help="Games for --matrix; use 'all' for the registry.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["heuristic", "alphabeta", "belief_alphabeta", "mcts", "is_puct"],
        help="Model keys for --matrix.",
    )
    parser.add_argument(
        "--include-diagnostics",
        action="store_true",
        help="Allow diagnostic-only model keys such as rl_tactical_guarded.",
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=list(MATRIX_PROFILES),
        default=["tiny", "default", "strong"],
        help="Budget profiles for --matrix.",
    )
    parser.add_argument(
        "--matrix-games-per-cell",
        type=int,
        default=None,
        help="Override profile game count for each matrix game/model/profile cell.",
    )
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=[],
        help="Model pairs for --paired-matrix, formatted model_a:model_b.",
    )
    parser.add_argument(
        "--paired-games-per-pair",
        type=int,
        default=10,
        help="Base seeds per pair; total games are doubled by seat swapping.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--games", "-n", type=int, default=2)
    parser.add_argument("--mcts-iterations", type=int, default=50)
    parser.add_argument("--mcts-time-limit-sec", type=float, default=None)
    parser.add_argument("--alphabeta-depth", type=int, default=None)
    parser.add_argument("--belief-worlds", type=int, default=1)
    parser.add_argument(
        "--pimc-worlds",
        type=int,
        default=1,
        help="Determinization worlds for agents that do not handle hidden info.",
    )
    parser.add_argument(
        "--rl-checkpoint-dir",
        default="checkpoints",
        help=(
            "Base checkpoint directory for rl and diagnostic "
            "rl_tactical_guarded benchmark model keys."
        ),
    )
    parser.add_argument(
        "--opening-suite",
        default=None,
        help=(
            "Optional fixed opening suite for paired 4IR benchmarks "
            "(e.g. standard, tactical)."
        ),
    )
    parser.add_argument(
        "--opening-limit",
        type=int,
        default=None,
        help="Limit number of opening positions used from --opening-suite.",
    )
    parser.add_argument(
        "--shared-pair-seeds",
        action="store_true",
        help="Use the same seed block for every pair in a paired matrix.",
    )
    parser.add_argument("--max-turns", type=int, default=10_000)
    add_seed_arg(parser, default=0)
    add_logging_args(parser)
    args = parser.parse_args()
    configure_from_args(args)

    if args.matrix and args.paired_matrix:
        parser.error("--matrix and --paired-matrix are mutually exclusive")
    _validate_model_keys(
        parser,
        args.models,
        include_diagnostics=args.include_diagnostics,
    )

    if args.matrix:
        matrix_games = (
            list(get_game_keys())
            if args.matrix_games == ["all"]
            else args.matrix_games
        )
        rows = run_benchmark_matrix(
            game_keys=matrix_games,
            model_keys=args.models,
            profile_names=args.profiles,
            seed=args.seed,
            max_turns=args.max_turns,
            pimc_worlds=args.pimc_worlds,
            games_per_cell=args.matrix_games_per_cell,
            rl_checkpoint_dir=args.rl_checkpoint_dir,
            verbose=True,
        )
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(f"\nWrote matrix JSON: {args.output_json}")
        return

    if args.paired_matrix:
        if not args.pairs:
            parser.error("--pairs is required with --paired-matrix")
        matrix_games = (
            list(get_game_keys())
            if args.matrix_games == ["all"]
            else args.matrix_games
        )
        model_pairs = []
        for raw_pair in args.pairs:
            if ":" not in raw_pair:
                parser.error(f"invalid pair {raw_pair!r}; expected model_a:model_b")
            left, right = raw_pair.split(":", 1)
            if left not in MATRIX_MODEL_KEYS:
                parser.error(f"unknown model key in pair: {left}")
            if right not in MATRIX_MODEL_KEYS:
                parser.error(f"unknown model key in pair: {right}")
            _validate_model_keys(
                parser,
                [left, right],
                include_diagnostics=args.include_diagnostics,
            )
            model_pairs.append((left, right))
        rows = run_paired_benchmark_matrix(
            game_keys=matrix_games,
            model_pairs=model_pairs,
            profile_names=args.profiles,
            seed=args.seed,
            max_turns=args.max_turns,
            pimc_worlds=args.pimc_worlds,
            games_per_pair=args.paired_games_per_pair,
            rl_checkpoint_dir=args.rl_checkpoint_dir,
            opening_suite=args.opening_suite,
            opening_limit=args.opening_limit,
            shared_pair_seeds=args.shared_pair_seeds,
            verbose=True,
        )
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(f"\nWrote paired matrix JSON: {args.output_json}")
        return

    if args.game is None:
        parser.error("--game/-g is required unless --matrix is used")

    matchups = ["mcts", "alphabeta"] if args.matchup == "all" else [args.matchup]
    for matchup in matchups:
        run_fair_benchmark(
            game_key=args.game,
            matchup=matchup,
            games=args.games,
            seed=args.seed,
            mcts_iterations=args.mcts_iterations,
            mcts_time_limit_sec=args.mcts_time_limit_sec,
            alphabeta_depth=args.alphabeta_depth,
            belief_worlds=args.belief_worlds,
            pimc_worlds=args.pimc_worlds,
            max_turns=args.max_turns,
            verbose=True,
        )


def _validate_model_keys(
    parser: argparse.ArgumentParser,
    keys: list[str],
    *,
    include_diagnostics: bool,
) -> None:
    valid = set(MATRIX_MODEL_KEYS)
    diagnostic = set(DIAGNOSTIC_SEARCH_MODEL_KEYS) | {"rl_forced"}
    for key in keys:
        if key not in valid:
            parser.error(f"unknown model key: {key}")
        if key in diagnostic and not include_diagnostics:
            parser.error(
                f"{key!r} is diagnostic-only; pass --include-diagnostics to use it"
            )


if __name__ == "__main__":
    main()
