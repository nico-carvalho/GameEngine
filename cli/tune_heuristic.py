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
from dataclasses import dataclass
from typing import Any, Callable

from agents.base import Agent
from agents.defaults import (
    GA_OPPONENT,
    VALID_AGENT_KEYS,
    create_agent,
    make_heuristic,
    make_mcts,
    make_random,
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
from engine.game import Game
from experiments.heuristic_promotion import promote_heuristic_config_if_better
from experiments.logger import ExperimentLogger
from experiments.match_runner import run_match
from experiments.scoring import SCORING_SUITES
from experiments.search_benchmarking import (
    MATRIX_MODEL_KEYS,
    MATRIX_PROFILES,
    build_search_benchmark_agent,
)
from games.registry import make_game

HEURISTIC_WEIGHTS: dict[str, dict[str, float]] = {}
SEARCH_OPPONENT_KEYS = set(MATRIX_MODEL_KEYS) - set(VALID_AGENT_KEYS)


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


@dataclass(frozen=True)
class FitnessReport:
    fitness: float
    games: int
    wins: int
    draws: int
    losses: int
    aborts: int


def _load_default_weights() -> None:
    """Populate ``HEURISTIC_WEIGHTS`` lazily from each game's evaluation module."""
    if HEURISTIC_WEIGHTS:
        return
    from games.four_in_a_row.evaluation import DEFAULT_WEIGHTS as FIR_WEIGHTS
    from games.kingdomino.evaluation import DEFAULT_WEIGHTS as KD_WEIGHTS
    from games.odin.evaluation import DEFAULT_WEIGHTS as OD_WEIGHTS
    from games.schotten_totten.evaluation import DEFAULT_WEIGHTS as ST_WEIGHTS

    HEURISTIC_WEIGHTS["four_in_a_row"] = FIR_WEIGHTS
    HEURISTIC_WEIGHTS["schotten_totten"] = ST_WEIGHTS
    HEURISTIC_WEIGHTS["kingdomino"] = KD_WEIGHTS
    HEURISTIC_WEIGHTS["odin"] = OD_WEIGHTS


def _make_fitness_fn(
    settings: FitnessSettings,
) -> Callable[[dict[str, float]], float]:
    """Create a fitness function that scores a heuristic config."""

    def fitness(config: dict[str, float]) -> float:
        return _evaluate_config(config, settings)

    return fitness


def _make_weighted_agent(
    game: Game, weights: dict[str, float], game_name: str
) -> HeuristicAgent:
    """Create a HeuristicAgent with custom heuristic weights."""

    def custom_heuristic(g: Game, state: Any, player_id: int) -> float:
        if game_name == "four_in_a_row":
            from games.four_in_a_row.evaluation import evaluate
            return evaluate(g, state, player_id, weights=weights)
        if game_name == "odin":
            from games.odin.evaluation import evaluate
            return evaluate(state, player_id, weights=weights)
        if game_name == "schotten_totten":
            from games.schotten_totten.evaluation import evaluate
            return evaluate(g, state, player_id, weights=weights)
        if game_name == "kingdomino":
            from games.kingdomino.evaluation import evaluate
            return evaluate(g, state, player_id, weights=weights)
        return 0.0

    return HeuristicAgent(evaluator=custom_heuristic, label="Candidate")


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
        return 0.0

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
        other_rewards = [
            reward for pid, reward in result.rewards.items()
            if pid != candidate_pid
        ]
        best_other = max(other_rewards) if other_rewards else 0.0
        margin = candidate_reward - best_other
        scale = max(1e-9, settings.score_margin_scale)
        score += settings.score_margin_weight * math.tanh(margin / scale)
    return score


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
    candidate = _make_weighted_agent(game, config, settings.game_name)
    opponent = _create_opponent(settings.opponent_name)(game, seed)
    agents: list[Agent]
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
    for i in range(settings.games_per_eval):
        seed = settings.seed_base * 10_000 + i
        candidate_pid = i % settings.num_players if settings.seat_swap else 0
        score, result = _play_candidate_match(config, settings, seed, candidate_pid)
        total += score
        if not result.terminated_cleanly:
            aborts += 1
        elif result.winner == candidate_pid:
            wins += 1
        elif result.winner is None:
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
    )


def _evaluate_validation(
    config: dict[str, float],
    settings: FitnessSettings,
    validation_games: int,
    validation_seed: int,
    validation_opponent: str,
) -> FitnessReport:
    validation_settings = FitnessSettings(
        game_name=settings.game_name,
        num_players=settings.num_players,
        opponent_name=validation_opponent,
        games_per_eval=validation_games,
        seed_base=validation_seed,
        seat_swap=settings.seat_swap,
        pimc_worlds=settings.pimc_worlds,
        draw_score=settings.draw_score,
        score_margin_weight=settings.score_margin_weight,
        score_margin_scale=settings.score_margin_scale,
        win_speed_weight=settings.win_speed_weight,
        strict_matches=settings.strict_matches,
        max_turns=settings.max_turns,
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
) -> float:
    config, settings = task
    return _evaluate_config(config, settings)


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
            "belief_alphabeta, is_puct, and benchmark keys such as "
            "mcts_trunc_8_fast, mcts_full, is_puct_fast, and is_puct_strong."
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
            "Determinization worlds used by the shared match runner on "
            "imperfect-information games."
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
        help=(
            "Optional tiny tie-breaker for faster wins, added as "
            "weight / num_turns."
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
        "--workers", type=int, default=1,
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

    game = make_game(args.game, num_players=2, seed=args.seed)

    base_weights = HEURISTIC_WEIGHTS.get(args.game, {})
    if not base_weights:
        print(f"No default heuristic weights for {args.game}")
        return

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
    )
    fitness_fn = _make_fitness_fn(settings)

    print(f"\nGA Heuristic Tuning: {game.name}")
    print(f"Generations: {args.generations} | Population: {args.population}")
    print(
        f"Games per eval seeds: {args.games_per_eval} "
        f"| Opponent: {args.opponent}"
    )
    if args.seat_swap:
        print(
            "Seat swap: enabled "
            f"({args.games_per_eval} total games per config, balanced seats)"
        )
    else:
        print("Seat swap: disabled")
    if args.validation_games:
        validation_opponent = args.validation_opponent or args.opponent
        validation_seed = (
            args.validation_seed
            if args.validation_seed is not None
            else (args.seed or 0) + 9999
        )
        print(
            "Validation: "
            f"{args.validation_games} seed(s) vs {validation_opponent} "
            f"from seed base {validation_seed}"
        )
    print(f"Workers: {args.workers} (parallel)" if args.workers > 1 else "Workers: 1 (sequential)")
    print(f"Base weights: {base_weights}")
    print()

    worker_fn = _parallel_fitness if args.workers > 1 else None
    worker_args = settings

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
        n_workers=args.workers,
    )

    best = optimizer.run(verbose=True)

    print(f"\nBest config (fitness={best.fitness:.4f}):")
    for k, v in sorted(best.config.items()):
        print(f"  {k}: {v:.6f}")

    validation_report = None
    if args.validation_games:
        validation_opponent = args.validation_opponent or args.opponent
        validation_seed = (
            args.validation_seed
            if args.validation_seed is not None
            else (args.seed or 0) + 9999
        )
        validation_report = _evaluate_validation(
            best.config,
            settings,
            args.validation_games,
            validation_seed,
            validation_opponent,
        )
        print(
            "\nValidation fitness "
            f"vs {validation_opponent}: {validation_report.fitness:.4f}"
        )
        print(
            "Validation breakdown: "
            f"wins={validation_report.wins}, "
            f"draws={validation_report.draws}, "
            f"losses={validation_report.losses}, "
            f"aborts={validation_report.aborts}, "
            f"games={validation_report.games}"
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
            }
        )
    entry = registry.save(
        game=args.game,
        agent_type="heuristic",
        params=best.config,
        metadata=metadata,
    )
    print(f"\nSaved as: {entry}")

    if not args.skip_best_promotion:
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
            f"validation={validation_report.fitness if validation_report else None}"
        ),
    )
    print("Experiment logged.")

    if optimizer.history:
        history_path = f"{args.log_dir}/{args.game}_tuning_history.json"
        optimizer.save_history(history_path)
        print(f"History saved to: {history_path}")


if __name__ == "__main__":
    main()
