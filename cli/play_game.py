"""
CLI tool: Play a game interactively (human vs AI).

Usage:
    python -m cli.play_game --game schotten_totten --players human mcts
    python -m cli.play_game --game kingdomino --players human random random
"""

from __future__ import annotations

import argparse
import sys
from typing import List

from agents.base import Agent
from agents.defaults import INTERACTIVE
from agents.defaults import create_agent as make_framework_agent
from agents.determinization import wrap_if_imperfect
from agents.human_agent import HumanAgent
from cli.argparse_common import (
    add_agent_list_arg,
    add_game_arg,
    add_logging_args,
    add_seed_arg,
    configure_from_args,
)
from engine.environment import Environment
from engine.game import Game
from games.registry import make_game
from visualization.cli_renderer import CLIRenderer


def _create_seat_agent(name: str, game: Game) -> Agent:
    """Create an agent for one CLI seat; ``human`` is handled outside defaults."""
    if name.lower() == "human":
        return HumanAgent()
    return make_framework_agent(name, game=game, profile=INTERACTIVE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Play a board game")
    add_game_arg(parser)
    # ``--players`` (not ``--agents``) is kept for backwards compatibility
    # with the pre-refactor CLI; ``include_human=True`` accepts ``human``.
    add_agent_list_arg(
        parser,
        flag="--players",
        short="-p",
        include_human=True,
        help_text="Player types, one per seat (human allowed).",
    )
    add_seed_arg(parser)
    add_logging_args(parser)
    args = parser.parse_args()
    configure_from_args(args)

    game = make_game(args.game, num_players=len(args.players), seed=args.seed)

    if len(args.players) != game.num_players:
        print(
            f"Error: {game.name} requires {game.num_players} players, "
            f"got {len(args.players)}"
        )
        sys.exit(1)

    raw_agents = [_create_seat_agent(p, game) for p in args.players]
    # POLICY: non-human agents on imperfect-information games are wrapped
    # with a determinization sampler so they cannot read hidden info.
    # See README § "Imperfect-Information Policy".
    agents: List[Agent] = []
    for i, a in enumerate(raw_agents):
        if isinstance(a, HumanAgent):
            agents.append(a)
        else:
            agents.append(wrap_if_imperfect(
                a, game,
                num_worlds=INTERACTIVE.pimc_worlds,
                seed=(args.seed or 0) + i,
            ))
    has_human = any(isinstance(a, HumanAgent) for a in raw_agents)

    renderer = CLIRenderer(game)
    env = Environment(game, agents, verbose=has_human)
    result = env.run()

    renderer.render_result(result)


if __name__ == "__main__":
    main()
