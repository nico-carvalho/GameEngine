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
import math
from collections import Counter
from dataclasses import dataclass
from dataclasses import replace
from typing import Callable

from agents.base import Agent
from agents.defaults import (
    GA_OPPONENT,
    VALID_AGENT_KEYS,
    create_agent,
    make_heuristic,
    make_mcts,
    make_random,
    make_weighted_heuristic,
)
from agents.heuristic_agent import HeuristicAgent
from algorithms.evolutionary.genetic import GeneticOptimizer
from cli.argparse_common import (
    add_game_arg,
    add_logging_args,
    add_seed_arg,
    configure_from_args,
)
from engine.config_registry import ConfigRegistry
from engine.environment import MatchResult
from engine.action_policy import ActionPolicyMode
from engine.game import Game
from experiments.heuristic_promotion import promote_heuristic_config_if_better
from experiments.logger import ExperimentLogger
from experiments.match_runner import run_match
from experiments.scoring import SCORING_SUITES
from experiments.search_benchmarking import (
    MATRIX_PROFILES,
    build_search_benchmark_agent,
    search_model_keys,
)
from games.registry import get_game_spec, make_game

HEURISTIC_WEIGHTS: dict[str, dict[str, float]] = {}
SEARCH_OPPONENT_KEYS = set(search_model_keys()) - set(VALID_AGENT_KEYS)


@dataclass(frozen=True)
class FitnessSettings:
    """Static GA fitness settings shared by sequential and worker modes."""

    game_name: str
    num_players: int
    opponent_name: str
    games_per_eval: int
    seed_base: int
    seat_swap: bool
    pimc_worlds: int
    draw_score: float
    score_margin_weight: float
    score_margin_scale: float
    win_speed_weight: float
    strict_matches: bool
    max_turns: int
    generation_index: int = 0
    seed_batch_stride: int = 0
    log_match_aborts: bool = False
    solitaire_outcome_scoring: bool = False
    solitaire_loss_progress_weight: float = 0.20
    solitaire_max_turn_abort_score: float = -0.25
    framework_abort_score: float = -0.50


@dataclass(frozen=True)
class FitnessReport:
    fitness: float
    games: int
    wins: int
    draws: int
    losses: int
    aborts: int
    outcome_counts: dict[str, int]
    avg_turns: float
    avg_win_turns: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "fitness": self.fitness,
            "games": self.games,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.losses,
            "aborts": self.aborts,
            "outcome_counts": dict(sorted(self.outcome_counts.items())),
            "avg_turns": self.avg_turns,
            "avg_win_turns": self.avg_win_turns,
        }

    def summary(self) -> str:
        max_turns = self.outcome_counts.get("abort:max_turns_exceeded", 0)
        win_turns = f"{self.avg_win_turns:.1f}" if self.avg_win_turns is not None else "n/a"
        return (
            f"wins={self.wins}/{self.games}, losses={self.losses}, "
            f"aborts={self.aborts} (max_turns={max_turns}), "
            f"avg_win_turns={win_turns}"
        )


def _load_default_weights() -> None:
    """Populate ``HEURISTIC_WEIGHTS`` lazily from each game's evaluation module."""
    if HEURISTIC_WEIGHTS:
        return
    from games.four_in_a_row.evaluation import DEFAULT_WEIGHTS as FIR_WEIGHTS
    from games.kingdomino.evaluation import DEFAULT_WEIGHTS as KD_WEIGHTS
    from games.odin.evaluation import DEFAULT_WEIGHTS as OD_WEIGHTS
    from games.schotten_totten.evaluation import DEFAULT_WEIGHTS as ST_WEIGHTS
    from games.solitaire.evaluation import DEFAULT_WEIGHTS as SOL_WEIGHTS

    HEURISTIC_WEIGHTS["four_in_a_row"] = FIR_WEIGHTS
    HEURISTIC_WEIGHTS["schotten_totten"] = ST_WEIGHTS
    HEURISTIC_WEIGHTS["kingdomino"] = KD_WEIGHTS
    HEURISTIC_WEIGHTS["odin"] = OD_WEIGHTS
    HEURISTIC_WEIGHTS["solitaire"] = SOL_WEIGHTS


def _make_fitness_fn(
    settings: FitnessSettings,
) -> Callable[[dict[str, float]], FitnessReport]:
    """Create a fitness function that scores a heuristic config."""

    def fitness(config: dict[str, float]) -> FitnessReport:
        return _evaluate_report(config, settings)

    return fitness


def _make_weighted_agent(game: Game, weights: dict[str, float]) -> HeuristicAgent:
    """Create a HeuristicAgent with custom heuristic weights.

    Keep the candidate action policy aligned with the default UI heuristic
    (`heuristic`), so GA tuning measures the same decision boundary players see.
    """
    return make_weighted_heuristic(
        game,
        weights,
        label="Candidate",
        action_policy_mode=ActionPolicyMode.GUARDED,
    )


def _create_opponent(name: str) -> Callable[[Game, int], Agent]:
    """Build the GA sparring partner factory.

    Uses the ``GA_OPPONENT`` profile so the MCTS opponent iteration budget
    (intentionally small for fast fitness evaluation) lives in one place
    — see ``agents/defaults.py``.
    """

    def factory(game: Game, seed: int) -> Agent:
        if name == "random":
            return make_random()
        if name == "heuristic":
            return make_heuristic(game=game)
        if name == "mcts":
            return make_mcts(profile=GA_OPPONENT, label="MCTS-Opponent")
        if name in SEARCH_OPPONENT_KEYS:
            return build_search_benchmark_agent(
                name,
                game=game,
                profile=MATRIX_PROFILES["default"],
                seed=seed,
            )
        return create_agent(name, game=game, profile=GA_OPPONENT)

    return factory


def _match_candidate_score(
    result: MatchResult,
    candidate_pid: int,
    settings: FitnessSettings,
) -> float:
    """Score one match from the candidate seat's point of view."""
    if not result.terminated_cleanly:
        if settings.solitaire_outcome_scoring and result.abort_reason == "max_turns_exceeded":
            return settings.solitaire_max_turn_abort_score
        return settings.framework_abort_score if settings.solitaire_outcome_scoring else 0.0

    if len(result.rewards) == 1:
        score = result.rewards.get(candidate_pid, 0.0)
        if score > 0.0 and settings.win_speed_weight:
            score += settings.win_speed_weight / max(1, result.num_turns)
        elif settings.solitaire_outcome_scoring:
            score += settings.solitaire_loss_progress_weight * _solitaire_progress_score(result)
        return score

    if result.winner == candidate_pid:
        score = 1.0
        if settings.win_speed_weight:
            score += settings.win_speed_weight / max(1, result.num_turns)
    elif result.winner is None:
        score = settings.draw_score
    else:
        score = 0.0

    if settings.score_margin_weight:
        candidate_reward = result.rewards.get(candidate_pid, 0.0)
        other_rewards = [reward for pid, reward in result.rewards.items() if pid != candidate_pid]
        best_other = max(other_rewards) if other_rewards else 0.0
        margin = candidate_reward - best_other
        scale = max(1e-9, settings.score_margin_scale)
        score += settings.score_margin_weight * math.tanh(margin / scale)
    return score


def _solitaire_progress_score(result: MatchResult) -> float:
    """Small partial-credit signal for clean non-winning Solitaire terminals."""
    metrics = result.state_metrics
    foundation = float(metrics.get("foundation_count", 0.0)) / 52.0
    hidden_revealed = 1.0 - (float(metrics.get("face_down_tableau_count", 21.0)) / 21.0)
    progress = 0.70 * foundation + 0.30 * hidden_revealed
    if result.terminal_reason == "repeated_position":
        progress *= 0.50
    return max(0.0, min(1.0, progress))


def _play_candidate_match(
    config: dict[str, float],
    settings: FitnessSettings,
    seed: int,
    candidate_pid: int,
) -> tuple[float, MatchResult]:
    game = make_game(
        settings.game_name,
        num_players=settings.num_players,
        seed=seed,
    )
    candidate = _make_weighted_agent(game, config)
    agents: list[Agent]
    if settings.num_players == 1:
        agents = [candidate]
        candidate_pid = 0
    else:
        opponent = _create_opponent(settings.opponent_name)(game, seed)
        if candidate_pid == 0:
            agents = [candidate, opponent]
        else:
            agents = [opponent, candidate]
    result = run_match(
        game,
        agents,
        chance_seed=seed,
        determinization_seed=seed,
        strict=settings.strict_matches,
        strict_reproducible=True,
        pimc_worlds=settings.pimc_worlds,
        max_turns=settings.max_turns,
        log_aborts=settings.log_match_aborts,
    )
    return _match_candidate_score(result, candidate_pid, settings), result


def _evaluate_config(
    config: dict[str, float],
    settings: FitnessSettings,
) -> float:
    return _evaluate_report(config, settings).fitness


def _evaluate_report(
    config: dict[str, float],
    settings: FitnessSettings,
) -> FitnessReport:
    total = 0.0
    wins = draws = losses = aborts = 0
    total_turns = 0
    win_turns: list[int] = []
    outcome_counts: Counter[str] = Counter()
    for i in range(settings.games_per_eval):
        seed = _candidate_seed(settings, i)
        candidate_pid = i % settings.num_players if settings.seat_swap else 0
        score, result = _play_candidate_match(config, settings, seed, candidate_pid)
        total += score
        total_turns += result.num_turns
        outcome = _candidate_outcome_name(result, candidate_pid)
        outcome_counts[outcome] += 1
        if outcome.startswith("abort:"):
            aborts += 1
        elif outcome == "win":
            wins += 1
            win_turns.append(result.num_turns)
        elif outcome == "draw":
            draws += 1
        else:
            losses += 1
    games = max(1, settings.games_per_eval)
    return FitnessReport(
        fitness=total / games,
        games=settings.games_per_eval,
        wins=wins,
        draws=draws,
        losses=losses,
        aborts=aborts,
        outcome_counts=dict(outcome_counts),
        avg_turns=total_turns / games,
        avg_win_turns=(sum(win_turns) / len(win_turns)) if win_turns else None,
    )


def _candidate_seed(settings: FitnessSettings, index: int) -> int:
    return (
        settings.seed_base * 10_000 + settings.generation_index * settings.seed_batch_stride + index
    )


def _candidate_outcome_name(result: MatchResult, candidate_pid: int) -> str:
    if not result.terminated_cleanly:
        return f"abort:{result.abort_reason or 'unknown'}"
    if len(result.rewards) == 1:
        if result.rewards.get(candidate_pid, 0.0) > 0.0:
            return "win"
        return f"loss:{result.terminal_reason or 'loss'}"
    if result.winner == candidate_pid:
        return "win"
    if result.winner is None:
        return "draw"
    return "loss"


def _evaluate_validation(
    config: dict[str, float],
    settings: FitnessSettings,
    validation_games: int,
    validation_seed: int,
    validation_opponent: str,
) -> FitnessReport:
    validation_settings = replace(
        settings,
        opponent_name=validation_opponent,
        games_per_eval=validation_games,
        seed_base=validation_seed,
        generation_index=0,
        seed_batch_stride=0,
    )
    return _evaluate_report(config, validation_settings)


# ---------------------------------------------------------------------------
# Parallel fitness worker
# ---------------------------------------------------------------------------
#
# Module-level (i.e. picklable) function used by ``GeneticOptimizer`` when
# ``--workers > 1``.  It receives ``(config_dict, worker_args)`` where
# ``worker_args`` is a tuple of static, hashable settings for the run.
# Each worker re-registers the game classes once per process (cheap) and
# then plays ``games_per_eval`` full games of ``candidate vs opponent``.
#
# Correctness: the candidate always plays seat 0 and the opponent seat 1.
# Seeds are derived deterministically from ``seed_base`` so each
# individual sees the same game distribution across generations — noise
# between configs comes only from weight differences, not seed drift.


def _parallel_fitness(
    task: tuple[dict[str, float], FitnessSettings],
) -> FitnessReport:
    config, settings = task
    return _evaluate_report(config, settings)


def main() -> None:
    _load_default_weights()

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

    spec = get_game_spec(args.game)
    game = make_game(args.game, num_players=spec.default_players, seed=args.seed)

    base_weights = HEURISTIC_WEIGHTS.get(args.game, {})
    if not base_weights:
        print(f"No default heuristic weights for {args.game}")
        return
    if args.rotate_eval_seeds and args.fixed_eval_seeds:
        parser.error("--rotate-eval-seeds and --fixed-eval-seeds cannot both be set")

    solitaire_outcome_scoring = args.game == "solitaire" and not args.legacy_fitness
    rotate_eval_seeds = args.rotate_eval_seeds or (
        args.game == "solitaire" and not args.fixed_eval_seeds
    )
    seed_batch_stride = 0
    if rotate_eval_seeds:
        seed_batch_stride = (
            args.eval_seed_stride if args.eval_seed_stride is not None else args.games_per_eval
        )
        if seed_batch_stride < 1:
            parser.error("--eval-seed-stride must be positive when seed rotation is enabled")
    validation_abort_rate_limit = args.max_validation_abort_rate
    if validation_abort_rate_limit is None and args.game == "solitaire" and args.validation_games:
        validation_abort_rate_limit = 0.10

    settings = FitnessSettings(
        game_name=args.game,
        num_players=game.num_players,
        opponent_name=args.opponent,
        games_per_eval=args.games_per_eval,
        seed_base=args.seed or 0,
        seat_swap=args.seat_swap,
        pimc_worlds=args.pimc_worlds,
        draw_score=args.draw_score,
        score_margin_weight=args.score_margin_weight,
        score_margin_scale=args.score_margin_scale,
        win_speed_weight=args.win_speed_weight,
        strict_matches=args.strict_matches,
        max_turns=args.max_turns,
        seed_batch_stride=seed_batch_stride,
        log_match_aborts=args.show_match_abort_warnings,
        solitaire_outcome_scoring=solitaire_outcome_scoring,
        solitaire_loss_progress_weight=args.solitaire_loss_progress_weight,
        solitaire_max_turn_abort_score=args.solitaire_max_turn_abort_score,
        framework_abort_score=args.framework_abort_score,
    )
    fitness_fn = _make_fitness_fn(settings)

    print(f"\nGA Heuristic Tuning: {game.name}")
    print(f"Generations: {args.generations} | Population: {args.population}")
    print(f"Games per eval seeds: {args.games_per_eval} | Opponent: {args.opponent}")
    if args.seat_swap:
        print(f"Seat swap: enabled ({args.games_per_eval} total games per config, balanced seats)")
    else:
        print("Seat swap: disabled")
    print(
        "Seed batches: "
        + (
            f"rotating per generation (stride={seed_batch_stride})"
            if rotate_eval_seeds
            else "fixed across generations"
        )
    )
    if solitaire_outcome_scoring:
        print(
            "Solitaire scoring: outcome-aware "
            f"(clean-loss progress weight={args.solitaire_loss_progress_weight}, "
            f"max-turn abort score={args.solitaire_max_turn_abort_score})"
        )
    if args.validation_games:
        validation_opponent = args.validation_opponent or args.opponent
        validation_seed = (
            args.validation_seed if args.validation_seed is not None else (args.seed or 0) + 9999
        )
        print(
            "Validation: "
            f"{args.validation_games} seed(s) vs {validation_opponent} "
            f"from seed base {validation_seed}"
        )
        if validation_abort_rate_limit is not None:
            print(f"Validation abort-rate gate: <= {validation_abort_rate_limit:.1%}")
    print(f"Workers: {args.workers} (parallel)" if args.workers > 1 else "Workers: 1 (sequential)")
    print(f"Base weights: {base_weights}")
    print()

    worker_fn = _parallel_fitness
    worker_args = settings
    worker_args_factory = (
        (lambda generation: replace(settings, generation_index=generation))
        if rotate_eval_seeds
        else None
    )

    optimizer = GeneticOptimizer(
        base_config=base_weights,
        fitness_fn=fitness_fn,
        population_size=args.population,
        generations=args.generations,
        mutation_rate=args.mutation_rate,
        mutation_scale=args.mutation_scale,
        seed=args.seed,
        worker_fn=worker_fn,
        worker_args=worker_args,
        worker_args_factory=worker_args_factory,
        n_workers=args.workers,
    )

    best = optimizer.run(verbose=True)

    print(f"\nBest config (fitness={best.fitness:.4f}):")
    for k, v in sorted(best.config.items()):
        print(f"  {k}: {v:.6f}")

    validation_report = None
    validation_abort_gate_passed = True
    validation_abort_rate = None
    if args.validation_games:
        validation_opponent = args.validation_opponent or args.opponent
        validation_seed = (
            args.validation_seed if args.validation_seed is not None else (args.seed or 0) + 9999
        )
        validation_report = _evaluate_validation(
            best.config,
            settings,
            args.validation_games,
            validation_seed,
            validation_opponent,
        )
        print(f"\nValidation fitness vs {validation_opponent}: {validation_report.fitness:.4f}")
        print(
            "Validation breakdown: "
            f"wins={validation_report.wins}, "
            f"draws={validation_report.draws}, "
            f"losses={validation_report.losses}, "
            f"aborts={validation_report.aborts}, "
            f"games={validation_report.games}"
        )
        print(
            "Validation outcomes: "
            + ", ".join(
                f"{key}={value}" for key, value in sorted(validation_report.outcome_counts.items())
            )
        )
        if validation_report.avg_win_turns is not None:
            print(f"Validation avg winning turns: {validation_report.avg_win_turns:.1f}")
        if validation_abort_rate_limit is not None:
            validation_abort_rate = validation_report.aborts / max(1, validation_report.games)
            validation_abort_gate_passed = validation_abort_rate <= validation_abort_rate_limit
            print(
                "Validation abort-rate gate: "
                f"{validation_abort_rate:.1%} <= {validation_abort_rate_limit:.1%} "
                f"({'passed' if validation_abort_gate_passed else 'failed'})"
            )

    registry = ConfigRegistry(base_dir=args.config_dir)
    metadata = {
        "fitness": best.fitness,
        "opponent": args.opponent,
        "generations": args.generations,
        "population": args.population,
        "games_per_eval": args.games_per_eval,
        "seat_swap": args.seat_swap,
        "pimc_worlds": args.pimc_worlds,
        "draw_score": args.draw_score,
        "score_margin_weight": args.score_margin_weight,
        "score_margin_scale": args.score_margin_scale,
        "win_speed_weight": args.win_speed_weight,
        "strict_matches": args.strict_matches,
        "max_turns": args.max_turns,
        "seed_rotation": rotate_eval_seeds,
        "seed_batch_stride": seed_batch_stride,
        "solitaire_outcome_scoring": solitaire_outcome_scoring,
        "solitaire_loss_progress_weight": args.solitaire_loss_progress_weight,
        "solitaire_max_turn_abort_score": args.solitaire_max_turn_abort_score,
        "framework_abort_score": args.framework_abort_score,
    }
    if validation_report is not None:
        metadata.update(
            {
                "validation_fitness": validation_report.fitness,
                "validation_games": args.validation_games,
                "validation_opponent": args.validation_opponent or args.opponent,
                "validation_seed": (
                    args.validation_seed
                    if args.validation_seed is not None
                    else (args.seed or 0) + 9999
                ),
                "validation_wins": validation_report.wins,
                "validation_draws": validation_report.draws,
                "validation_losses": validation_report.losses,
                "validation_aborts": validation_report.aborts,
                "validation_outcome_counts": validation_report.outcome_counts,
                "validation_avg_turns": validation_report.avg_turns,
                "validation_avg_win_turns": validation_report.avg_win_turns,
                "validation_abort_rate": validation_abort_rate,
                "validation_abort_rate_limit": validation_abort_rate_limit,
                "validation_abort_gate_passed": validation_abort_gate_passed,
            }
        )
    entry = registry.save(
        game=args.game,
        agent_type="heuristic",
        params=best.config,
        metadata=metadata,
    )
    print(f"\nSaved as: {entry}")

    if not args.skip_best_promotion and validation_abort_gate_passed:
        promotion = promote_heuristic_config_if_better(
            game_key=args.game,
            candidate=entry,
            config_dir=args.config_dir,
            suite_name=args.promotion_suite,
            profile_name="tiny",
            seed=args.seed or 0,
            max_turns=args.max_turns,
            pimc_worlds=args.pimc_worlds,
        )
        print(
            "Best-model promotion: "
            f"{'promoted' if promotion.promoted else 'kept incumbent'} "
            f"({promotion.reason})"
        )
    elif not args.skip_best_promotion:
        print("Best-model promotion: kept incumbent (validation abort-rate gate failed)")

    logger = ExperimentLogger(log_dir=args.log_dir)
    logger.log_tuning(
        game=args.game,
        agent_type="heuristic",
        generations=args.generations,
        population_size=args.population,
        best_config=best.config,
        best_fitness=best.fitness,
        notes=(
            f"Opponent: {args.opponent}; seat_swap={args.seat_swap}; "
            f"seed_rotation={rotate_eval_seeds}; "
            f"validation={validation_report.fitness if validation_report else None}; "
            f"validation_aborts={validation_report.aborts if validation_report else None}"
        ),
    )
    print("Experiment logged.")

    if optimizer.history:
        history_path = f"{args.log_dir}/{args.game}_tuning_history.json"
        optimizer.save_history(history_path)
        print(f"History saved to: {history_path}")


if __name__ == "__main__":
    main()
