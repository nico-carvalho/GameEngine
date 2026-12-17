"""Generate search-supervised policy/value data.

Example:
    python -m cli.generate_search_data --game schotten_totten \
        --teacher belief_alphabeta --games 2 --teacher-depth 1 --teacher-worlds 2
"""

from __future__ import annotations

import argparse
from pathlib import Path

from agents.base import Agent
from agents.defaults import AgentRequest
from agents.factory import Option
from cli.argparse_common import add_seed_arg
from games.registry import make_game
from rl.registry import learning_games
from rl.search_data import SearchDataConfig, generate_search_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate search RL data")
    parser.add_argument("--game", "-g", required=True, choices=learning_games("collection"))
    parser.add_argument(
        "--teacher",
        choices=["belief_alphabeta", "is_puct", "alphabeta", "mcts"],
        default="belief_alphabeta",
        help="Search teacher used to create policy targets.",
    )
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--num-players", type=int, default=None)
    parser.add_argument("--max-turns", type=int, default=10_000)
    parser.add_argument("--teacher-depth", type=int, default=None)
    parser.add_argument("--teacher-worlds", type=int, default=4)
    parser.add_argument("--teacher-iterations", type=int, default=100)
    parser.add_argument(
        "--teacher-rollout-truncation-depth",
        type=int,
        default=0,
        help=(
            "Rollout truncation depth for MCTS/IS-PUCT teachers. Use 8 to "
            "match the mcts_trunc_8 family; 0 rolls out to terminal."
        ),
    )
    parser.add_argument("--risk-lambda", type=float, default=0.25)
    parser.add_argument("--value-temperature", type=float, default=0.25)
    parser.add_argument(
        "--opening-suite",
        default=None,
        help=("Optional fixed opening suite for 4IR data generation (e.g. standard, tactical)."),
    )
    parser.add_argument(
        "--opening-limit",
        type=int,
        default=None,
        help="Limit positions used from --opening-suite.",
    )
    parser.add_argument(
        "--random-openings",
        type=int,
        default=0,
        help="Generate this many random non-terminal starting prefixes.",
    )
    parser.add_argument(
        "--random-opening-min-plies",
        type=int,
        default=0,
        help="Minimum random prefix length for --random-openings.",
    )
    parser.add_argument(
        "--random-opening-max-plies",
        type=int,
        default=16,
        help="Maximum random prefix length for --random-openings.",
    )
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="Skip duplicate observation/legal-mask examples while writing data.",
    )
    parser.add_argument(
        "--allow-non-belief-teacher",
        action="store_true",
        help=(
            "Allow plain alpha-beta/MCTS on imperfect-information games. "
            "Useful only for explicit baseline experiments."
        ),
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output JSONL path. Defaults to artifacts/search_data/<game>_<teacher>.jsonl.",
    )
    add_seed_arg(parser)
    args = parser.parse_args()

    game = make_game(args.game, num_players=args.num_players, seed=args.seed)
    output = (
        Path(args.out)
        if args.out
        else Path("artifacts") / "search_data" / (f"{args.game}_{args.teacher}.jsonl")
    )
    options: dict[str, Option] = {}
    if args.teacher in {"alphabeta", "belief_alphabeta"}:
        if args.teacher_depth is not None:
            options["depth"] = args.teacher_depth
        if args.teacher == "belief_alphabeta":
            options.update(num_worlds=args.teacher_worlds, risk_lambda=args.risk_lambda)
    else:
        options.update(
            iterations=args.teacher_iterations,
            rollout_truncation_depth=args.teacher_rollout_truncation_depth,
        )

    def agent_factory(player_id: int, seed: int | None = None) -> Agent:
        label = f"{args.teacher}(P{player_id})"
        return AgentRequest(args.teacher, "teacher", label=label, overrides=tuple(options.items()))(
            seed, game=game
        )

    config = SearchDataConfig(
        games=args.games,
        max_turns=args.max_turns,
        value_temperature=args.value_temperature,
        seed=args.seed,
        require_belief_for_imperfect=not args.allow_non_belief_teacher,
        opening_suite=args.opening_suite,
        opening_limit=args.opening_limit,
        random_openings=args.random_openings,
        random_opening_min_plies=args.random_opening_min_plies,
        random_opening_max_plies=args.random_opening_max_plies,
        dedupe=args.dedupe,
    )
    _, summary = generate_search_data(
        game,
        agent_factory,
        config=config,
        output_path=output,
    )

    print(f"\nSearch data: {game.name}")
    print(f"Teacher: {args.teacher}")
    print(f"Games: {summary.games}")
    if args.opening_suite:
        print(f"Opening suite: {args.opening_suite}")
    if args.random_openings:
        print(f"Random openings: {args.random_openings}")
    if args.teacher in {"mcts", "is_puct"}:
        print(f"Rollout truncation depth: {args.teacher_rollout_truncation_depth}")
    print(f"Dedupe: {args.dedupe}")
    if args.allow_non_belief_teacher:
        print(
            "Teacher integrity: diagnostic non-belief teacher allowed "
            "(labels are not clean belief-search targets)"
        )
    print(f"Examples: {summary.examples}")
    print(f"Skipped examples: {summary.skipped_examples}")
    print(f"Output: {summary.output_path}")
    print(f"Generation manifest: {summary.output_path}.generation.json")


if __name__ == "__main__":
    main()
