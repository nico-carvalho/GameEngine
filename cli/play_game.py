"""
CLI tool: Play a game interactively (human vs AI).

Usage:
    python -m cli.play_game --game schotten_totten --players human mcts
    python -m cli.play_game --game kingdomino --players human random random
"""

from __future__ import annotations

import argparse
import sys

from agents.base import Agent
from agents.defaults import INTERACTIVE, AgentRequest
from agents.determinization import wrap_if_imperfect
from agents.human_agent import HumanAgent, HumanCancelled
from agents.profiles import play_worlds
from cli.argparse_common import (
    add_agent_list_arg,
    add_game_arg,
    add_logging_args,
    add_seed_arg,
    configure_from_args,
)
from engine.environment import Environment
from engine.game import Game
from engine.seeds import resolve_seed
from games.registry import make_game
from visualization.cli_renderer import CLIRenderer


def _create_seat_agent(name: str, game: Game, seed: int | None = None) -> Agent:
    """Create an agent for one CLI seat; ``human`` is handled outside defaults."""
    if name.lower() == "human":
        return HumanAgent()
    return AgentRequest(name, "cli", INTERACTIVE)(seed, game=game)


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
    parser.add_argument(
        "--board-size",
        type=int,
        choices=[5, 7],
        default=None,
        help="Kingdomino: 5x5, or 7x7 Mighty Duel for two players",
    )
    add_logging_args(parser)
    args = parser.parse_args()
    configure_from_args(args)
    args.seed = resolve_seed(args.seed)
    print(f"Master seed: {args.seed}")

    if args.board_size is not None and args.game != "kingdomino":
        parser.error("--board-size applies to Kingdomino only")
    options = {"board_size": args.board_size} if args.board_size is not None else {}
    game = make_game(args.game, num_players=len(args.players), seed=args.seed, **options)

    if len(args.players) != game.num_players:
        print(f"Error: {game.name} requires {game.num_players} players, got {len(args.players)}")
        sys.exit(1)

    raw_agents = [
        _create_seat_agent(name, game, args.seed + seat) for seat, name in enumerate(args.players)
    ]
    # POLICY: non-human agents on imperfect-information games are wrapped
    # with a determinization sampler so they cannot read hidden info.
    # See README § "Imperfect-Information Policy".
    agents: list[Agent] = []
    for i, a in enumerate(raw_agents):
        if isinstance(a, HumanAgent):
            agents.append(a)
        else:
            agents.append(
                wrap_if_imperfect(
                    a,
                    game,
                    num_worlds=play_worlds(game),
                    seed=args.seed + i,
                )
            )
    has_human = any(isinstance(a, HumanAgent) for a in raw_agents)

    viewer = next((i for i, a in enumerate(raw_agents) if isinstance(a, HumanAgent)), 0)

    def display(state: object) -> None:
        nonlocal viewer
        if not game.is_terminal(state) and not game.is_chance_node(state):
            actor = game.current_player(state)
            if isinstance(raw_agents[actor], HumanAgent):
                viewer = actor
        print(game.observation_string(state, viewer))
        print()

    renderer = CLIRenderer(game)
    env = Environment(game, agents, verbose=has_human, render_fn=display, chance_seed=args.seed)
    try:
        result = env.run()
    except HumanCancelled as exc:
        print(f"\n{exc}")
        return

    print(f"Game key: {args.game}")
    renderer.render_result(result)


if __name__ == "__main__":
    main()
