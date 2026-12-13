"""Score any registered agent by strength and latency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cli.argparse_common import add_game_arg, add_seed_arg
from experiments.scoring import SCORING_SUITES, score_agent_keys
from experiments.search_benchmarking import (
    MATRIX_PROFILES,
    scoring_model_keys,
    validate_model_keys,
)
from games.registry import get_game_keys


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a candidate agent")
    add_game_arg(parser)
    parser.add_argument(
        "--candidate",
        required=True,
        help="Candidate model key to score.",
    )
    parser.add_argument(
        "--opponents",
        nargs="+",
        default=None,
        help="Override the suite's default opponents.",
    )
    parser.add_argument(
        "--include-diagnostics",
        action="store_true",
        help="Reserved compatibility flag; no diagnostic models are exposed.",
    )
    parser.add_argument(
        "--suite",
        choices=list(SCORING_SUITES),
        default="fast",
        help="Named scoring suite.",
    )
    parser.add_argument(
        "--profile",
        choices=list(MATRIX_PROFILES),
        default="tiny",
        help="Search budget profile for scored agents.",
    )
    parser.add_argument(
        "--alphabeta-time-limit-sec",
        type=float,
        default=None,
        help="Cooperative per-inner-search ordinary AlphaBeta limit (both sides).",
    )
    parser.add_argument("--max-turns", type=int, default=10_000)
    parser.add_argument("--pimc-worlds", type=int, default=1)
    parser.add_argument(
        "--num-players",
        type=int,
        default=None,
        help="Override the game default player count when the game supports it.",
    )
    parser.add_argument("--opening-suite", default=None)
    parser.add_argument("--opening-limit", type=int, default=None)
    parser.add_argument("--games-per-opponent", type=int, default=None)
    parser.add_argument("--max-avg-decision-ms", type=float, default=None)
    parser.add_argument("--max-p95-decision-ms", type=float, default=None)
    parser.add_argument(
        "--rl-checkpoint-dir",
        default="checkpoints",
        help="Checkpoint base directory for RL model keys.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    add_seed_arg(parser, default=0)
    args = parser.parse_args()

    if args.game not in get_game_keys():
        parser.error(f"unknown game: {args.game}")
    _validate_model_keys(
        parser,
        [args.candidate, *(args.opponents or [])],
        include_diagnostics=args.include_diagnostics,
    )

    from dataclasses import replace

    try:
        replace(
            MATRIX_PROFILES[args.profile], alphabeta_time_limit_sec=args.alphabeta_time_limit_sec
        )
    except ValueError as exc:
        parser.error(str(exc))
    scorecard = score_agent_keys(
        game_key=args.game,
        alphabeta_time_limit_sec=args.alphabeta_time_limit_sec,
        candidate_key=args.candidate,
        opponent_keys=args.opponents,
        suite_name=args.suite,
        profile_name=args.profile,
        seed=args.seed,
        num_players=args.num_players,
        max_turns=args.max_turns,
        pimc_worlds=args.pimc_worlds,
        rl_checkpoint_dir=args.rl_checkpoint_dir,
        max_avg_decision_ms=args.max_avg_decision_ms,
        max_p95_decision_ms=args.max_p95_decision_ms,
        opening_suite=args.opening_suite,
        opening_limit=args.opening_limit,
        games_per_opponent=args.games_per_opponent,
    )
    payload = scorecard.to_dict()

    print(f"\nAgent Score: {scorecard.candidate} on {scorecard.game}")
    print(f"Suite: {scorecard.suite} | Profile: {scorecard.profile}")
    print(
        f"Reward={scorecard.avg_reward:.3f} "
        f"({scorecard.wins}W/{scorecard.losses}L/{scorecard.draws}D) "
        f"rank={scorecard.avg_rank:.2f} "
        f"top={scorecard.top_reward_rate:.1%} "
        f"clean={scorecard.clean_game_rate:.1%}"
    )
    if scorecard.metadata.get("latency_available"):
        print(
            f"Latency avg={scorecard.avg_decision_ms:.1f}ms p95={scorecard.p95_decision_ms:.1f}ms"
        )
    else:
        print("Latency: unavailable (no measured decisions)")
    print(f"Gates: {'PASS' if scorecard.passed else 'FAIL'}")
    for gate in scorecard.gates:
        value = "n/a" if gate.value is None else f"{gate.value:.3f}"
        threshold = "n/a" if gate.threshold is None else f"{gate.threshold:.3f}"
        status = "PASS" if gate.passed else "FAIL"
        print(f"  {status} {gate.name}: {value} {gate.direction} {threshold}")
    for row in scorecard.opponents:
        print(
            f"  vs {row.opponent}: reward={row.avg_reward:.3f} "
            f"rank={row.avg_rank:.2f} "
            f"avg={row.avg_decision_ms:.1f}ms "
            f"p95={row.p95_decision_ms:.1f}ms"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Output: {args.output_json}")


def _validate_model_keys(
    parser: argparse.ArgumentParser,
    keys: list[str],
    *,
    include_diagnostics: bool,
) -> None:
    try:
        validate_model_keys(
            keys,
            valid_keys=scoring_model_keys(),
            include_diagnostics=include_diagnostics,
        )
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
