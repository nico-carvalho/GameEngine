"""
CLI tool: Benchmark agent performance.

Usage:
    python -m cli.benchmark_agents --game schotten_totten --agents mcts alphabeta --games 100
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

from agents.base import Agent
from agents.defaults import TOURNAMENT, create_agent
from cli.argparse_common import (
    add_agent_list_arg,
    add_game_arg,
    add_logging_args,
    add_seed_arg,
    agent_labels_for_slots,
    configure_from_args,
)
from engine.seeds import resolve_seed
from experiments.benchmark import Benchmark
from games.registry import make_game


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark agents")
    add_game_arg(parser)
    add_agent_list_arg(parser)
    parser.add_argument("--games", "-n", type=int, default=100)
    parser.add_argument("--max-turns", type=int, default=10_000)
    parser.add_argument("--pimc-worlds", type=int, default=1)
    parser.add_argument(
        "--lenient",
        action="store_true",
        help="Allow dirty matches to abort instead of raising engine errors.",
    )
    add_seed_arg(parser)
    add_logging_args(parser)
    args = parser.parse_args()
    configure_from_args(args)
    args.seed = resolve_seed(args.seed)
    print(f"Master seed: {args.seed}")

    game = make_game(args.game, num_players=len(args.agents), seed=args.seed)

    agents: dict[str, Agent] = {}
    agent_factories: dict[str, Callable[..., Agent]] = {}
    labels = agent_labels_for_slots(args.agents)
    for seat, (name, label) in enumerate(zip(args.agents, labels, strict=True)):
        agent = create_agent(
            name, game=game, label=label, profile=TOURNAMENT, seed=args.seed + seat
        )
        agents[label] = agent

        def factory(
            *, seed: int | None = None, agent_name: str = name, label: str = label
        ) -> Agent:
            return create_agent(
                agent_name,
                game=game,
                label=label,
                profile=TOURNAMENT,
                seed=seed,
            )

        agent_factories[label] = factory

    bench = Benchmark(
        game=game,
        agents=agents,
        num_games=args.games,
        seed=args.seed,
        strict=not args.lenient,
        strict_reproducible=not args.lenient,
        pimc_worlds=args.pimc_worlds,
        max_turns=args.max_turns,
        agent_factories=agent_factories,
        game_factory=lambda seed: make_game(
            args.game,
            num_players=len(args.agents),
            seed=seed,
        ),
    )
    bench.run()


if __name__ == "__main__":
    main()
