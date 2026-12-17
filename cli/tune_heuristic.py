"""
CLI tool: Tune heuristic weights via genetic algorithm.

Usage:
    python -m cli.tune_heuristic --game odin --generations 30 --population 20
    python -m cli.tune_heuristic --game schotten_totten --generations 50 --opponent random
    python -m cli.tune_heuristic --game kingdomino --generations 20 --games-per-eval 30

    # Parallel fitness evaluation across N worker processes.  Speeds up
    # each generation by ~min(N, population_size).  Ideal N is the number
    # of physical cores.  Windows requires the script to be invoked with
    # ``python -m cli.tune_heuristic`` (done above) so the workers can
    # import the module.
    python -m cli.tune_heuristic --game schotten_totten --workers 8
"""

from __future__ import annotations

import argparse
from dataclasses import fields

from cli.argparse_common import (
    add_game_arg,
    add_logging_args,
    add_seed_arg,
    configure_from_args,
)
from experiments.heuristic_tuning import HEURISTIC_WEIGHTS as HEURISTIC_WEIGHTS
from experiments.heuristic_tuning import FitnessReport as FitnessReport
from experiments.heuristic_tuning import FitnessSettings as FitnessSettings
from experiments.heuristic_tuning import InvalidTuningOptions, TuningOptions, run_tuning
from experiments.heuristic_tuning import _candidate_outcome_name as _candidate_outcome_name
from experiments.heuristic_tuning import _candidate_seed as _candidate_seed
from experiments.heuristic_tuning import _evaluate_report as _evaluate_report
from experiments.heuristic_tuning import _evaluate_validation as _evaluate_validation
from experiments.heuristic_tuning import _load_default_weights as _load_default_weights
from experiments.heuristic_tuning import _make_weighted_agent as _make_weighted_agent
from experiments.heuristic_tuning import _match_candidate_score as _match_candidate_score
from experiments.heuristic_tuning import _parallel_fitness as _parallel_fitness
from experiments.heuristic_tuning import _play_candidate_match as _play_candidate_match
from experiments.heuristic_tuning import _solitaire_progress_score as _solitaire_progress_score
from experiments.scoring import SCORING_SUITES


def main() -> None:

    parser = argparse.ArgumentParser(description="Tune heuristic weights with GA")
    add_game_arg(parser)
    parser.add_argument("--generations", type=int, default=30)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--games-per-eval", type=int, default=20)
    parser.add_argument("--mutation-rate", type=float, default=0.3)
    parser.add_argument("--mutation-scale", type=float, default=0.08)
    parser.add_argument(
        "--opponent",
        default="random",
        help=(
            "Opponent key. Supports random, heuristic, mcts, alphabeta, "
            "belief_alphabeta, is_puct, mcts_trunc_8_fast, and is_puct_fast."
        ),
    )
    parser.add_argument(
        "--seat-swap",
        action="store_true",
        help=(
            "Split the requested games across both seats. For example, "
            "--games-per-eval 30 plays 15 games as seat 0 and 15 as seat 1."
        ),
    )
    parser.add_argument(
        "--pimc-worlds",
        type=int,
        default=1,
        help=(
            "Determinization worlds used by the shared match runner on imperfect-information games."
        ),
    )
    parser.add_argument(
        "--draw-score",
        type=float,
        default=0.5,
        help="Fitness score for exact ties.",
    )
    parser.add_argument(
        "--score-margin-weight",
        type=float,
        default=0.0,
        help="Optional secondary reward-margin tie-breaker. Default: disabled.",
    )
    parser.add_argument(
        "--score-margin-scale",
        type=float,
        default=10.0,
        help="Scale used to tanh-normalize reward margins.",
    )
    parser.add_argument(
        "--win-speed-weight",
        type=float,
        default=0.0,
        help=("Optional tiny tie-breaker for faster wins, added as weight / num_turns."),
    )
    parser.add_argument(
        "--legacy-fitness",
        action="store_true",
        help="Use the old win/draw/loss-only fitness. By default Solitaire uses outcome-aware scoring.",
    )
    parser.add_argument(
        "--solitaire-loss-progress-weight",
        type=float,
        default=0.20,
        help=(
            "Partial-credit weight for clean non-winning Solitaire terminals. "
            "Only used by outcome-aware Solitaire fitness."
        ),
    )
    parser.add_argument(
        "--solitaire-max-turn-abort-score",
        type=float,
        default=-0.25,
        help=(
            "Fitness score assigned to Solitaire matches that hit --max-turns "
            "before terminal. Only used by outcome-aware Solitaire fitness."
        ),
    )
    parser.add_argument(
        "--framework-abort-score",
        type=float,
        default=-0.50,
        help=(
            "Fitness score assigned to non-turn-cap framework aborts under outcome-aware fitness."
        ),
    )
    parser.add_argument(
        "--rotate-eval-seeds",
        action="store_true",
        help=(
            "Evaluate each generation on a new deterministic seed batch. "
            "Enabled by default for Solitaire."
        ),
    )
    parser.add_argument(
        "--fixed-eval-seeds",
        action="store_true",
        help="Disable Solitaire's default per-generation seed rotation.",
    )
    parser.add_argument(
        "--eval-seed-stride",
        type=int,
        default=None,
        help=(
            "Seed offset between generations when rotating eval seeds. "
            "Defaults to --games-per-eval."
        ),
    )
    parser.add_argument(
        "--show-match-abort-warnings",
        action="store_true",
        help="Show lenient-mode match abort warnings during GA evaluation.",
    )
    parser.add_argument(
        "--max-validation-abort-rate",
        type=float,
        default=None,
        help=(
            "Skip best-model promotion when validation abort rate exceeds this value. "
            "Defaults to 0.10 for Solitaire when validation is enabled."
        ),
    )
    parser.add_argument(
        "--strict-matches",
        action="store_true",
        help=(
            "Raise on illegal actions or turn-cap hits. By default the "
            "tuner penalizes aborted matches with fitness 0 so long GA "
            "runs keep moving."
        ),
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=10_000,
        help="Per-match turn cap used by the GA evaluator.",
    )
    parser.add_argument(
        "--validation-games",
        type=int,
        default=0,
        help="Holdout games to run after GA with the best config.",
    )
    parser.add_argument(
        "--validation-seed",
        type=int,
        default=None,
        help="Holdout seed base. Defaults to seed + 9999.",
    )
    parser.add_argument(
        "--validation-opponent",
        default=None,
        help="Holdout opponent key. Defaults to --opponent.",
    )
    add_seed_arg(parser)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument(
        "--skip-best-promotion",
        action="store_true",
        help="Do not compare the new config against best_model.json after saving.",
    )
    parser.add_argument(
        "--promotion-suite",
        choices=list(SCORING_SUITES),
        default="fast",
        help="Scoring suite used for best_model.json promotion.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of worker processes for parallel fitness evaluation. "
            "1 = sequential (default). N > 1 uses ProcessPoolExecutor; "
            "each generation is evaluated ~min(N, population) times faster. "
            "Ideal N = number of physical CPU cores."
        ),
    )
    add_logging_args(parser)
    args = parser.parse_args()
    configure_from_args(args)

    options = TuningOptions(
        **{field.name: getattr(args, field.name) for field in fields(TuningOptions)}
    )
    try:
        run_tuning(options)
    except InvalidTuningOptions as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
