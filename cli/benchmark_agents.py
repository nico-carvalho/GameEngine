"""
CLI tool: Benchmark agent performance.

Usage:
    python -m cli.benchmark_agents --game schotten_totten --agents mcts alphabeta --games 100
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

from agents.base import Agent
from agents.defaults import TOURNAMENT, AgentRequest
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
    parser.add_argument("--pimc-worlds", type=int, help="Override the GUI determinization count")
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

    labels = agent_labels_for_slots(args.agents)
    agent_factories: dict[str, Callable[..., Agent]] = {
        label: AgentRequest(name, "tournament", TOURNAMENT, label)
        for name, label in zip(args.agents, labels, strict=True)
    }
    agents = {label: factory(game=game) for label, factory in agent_factories.items()}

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
