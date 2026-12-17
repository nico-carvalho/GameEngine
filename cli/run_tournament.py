"""
CLI tool: Run agent tournaments.

Usage:
    python -m cli.run_tournament --game schotten_totten --agents mcts alphabeta random --games 50
    python -m cli.run_tournament --game kingdomino --agents mcts heuristic --games 100
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from functools import partial

from agents.base import Agent
from agents.defaults import TOURNAMENT, AgentRequest
from agents.human_agent import HumanAgent, HumanCancelled
from cli.argparse_common import (
    add_agent_list_arg,
    add_game_arg,
    add_logging_args,
    add_parallel_args,
    add_seed_arg,
    configure_from_args,
)
from cli.argparse_common import (
    agent_labels_for_slots as tournament_labels_for_slots,
)
from engine.seeds import resolve_seed
from experiments.parallel import GameFactory, seat_agent
from experiments.tournament import Tournament
from games.registry import get_game_spec, make_game


def main() -> None:
    parser = argparse.ArgumentParser(description="Run agent tournament")
    add_game_arg(parser)
    add_agent_list_arg(
        parser,
        include_human=True,
        help_text=(
            "Agent types to compete. Repeat a type for self-play; slots "
            "get labels like 'Heuristic #1' / 'Heuristic #2'."
        ),
    )
    parser.add_argument(
        "--games",
        "-n",
        type=int,
        default=50,
        help="Games per matchup",
    )
    parser.add_argument("--max-turns", type=int, default=10_000)
    parser.add_argument(
        "--num-players",
        type=int,
        default=None,
        help="Seats per game (defaults to the game's standard count).",
    )
    parser.add_argument("--pimc-worlds", type=int, help="Override the GUI determinization count")
    parser.add_argument(
        "--lenient",
        action="store_true",
        help="Allow dirty matches to abort instead of raising engine errors.",
    )
    add_seed_arg(parser)
    add_parallel_args(parser)
    add_logging_args(parser)
    args = parser.parse_args()
    if "human" in args.agents and (args.parallel or args.agents.count("human") > 1):
        parser.error("Use a single human in a sequential tournament")
    if (
        args.games < 1
        or args.max_turns < 1
        or (args.pimc_worlds is not None and args.pimc_worlds < 1)
    ):
        parser.error("Games, turns and worlds must be positive")
    configure_from_args(args)
    args.seed = resolve_seed(args.seed)
    print(f"Master seed: {args.seed}")

    spec = get_game_spec(args.game)
    num_players = spec.default_players if args.num_players is None else args.num_players
    if not spec.min_players <= num_players <= spec.max_players:
        parser.error(f"{args.game} supports {spec.min_players}-{spec.max_players} players")
    if len(args.agents) < num_players:
        parser.error(
            f"--agents needs at least {num_players} competitors for --num-players {num_players}"
        )
    game = make_game(args.game, num_players=num_players, seed=args.seed)

    slot_labels = tournament_labels_for_slots(args.agents)
    agent_fcts: dict[str, Callable[..., Agent]] = {
        label: partial(HumanAgent, label=label)
        if name == "human"
        else AgentRequest(name, "tournament", TOURNAMENT, label)
        for name, label in zip(args.agents, slot_labels, strict=True)
    }
    agents = {label: seat_agent(factory, game, args.seed) for label, factory in agent_fcts.items()}

    print(f"\nTournament: {game.name}")
    print(f"Agents: {list(agents.keys())}")
    print(f"Games per matchup: {args.games}")
    if args.parallel:
        print(f"Mode: parallel ({args.workers or 'auto'} workers)")
    print()

    game_factory = GameFactory(args.game, num_players=num_players)

    tournament = Tournament(
        game=game,
        agents=agents,
        games_per_matchup=args.games,
        verbose=True,
        parallel=args.parallel,
        num_workers=args.workers,
        game_factory=game_factory,
        agent_factories=agent_fcts,
        seed=args.seed,
        strict=not args.lenient,
        strict_reproducible=not args.lenient,
        pimc_worlds=args.pimc_worlds,
        max_turns=args.max_turns,
    )
    try:
        result = tournament.run()
    except HumanCancelled as exc:
        print(f"\n{exc}")
        return

    # Update Elo leaderboard and experiment log
    from experiments.leaderboard import EloLeaderboard
    from experiments.logger import ExperimentLogger

    lb = EloLeaderboard(log_dir="logs")
    if result.matches:
        rated = [m for m in result.matches if len(m.agent_labels) == 2 and m.score_eligible]
        if rated:
            lb.update_from_matches(args.game, rated)
            print()
            print(lb.display(game=args.game))

        logger = ExperimentLogger(log_dir="logs")
        win_rates = {lbl: result.win_rate(lbl) for lbl in result.agents}
        elo_ratings = {lbl: r.elo for lbl, r in lb.get_ratings(args.game).items()}
        logger.log_tournament(
            game=args.game,
            agents=list(agents.keys()),
            games_per_matchup=args.games,
            win_rates=win_rates,
            elo_ratings=elo_ratings,
        )
        print(
            "\nExperiment logged.",
            "Elo updated." if rated else "No eligible two-player match for Elo.",
        )
    else:
        print()
        print("No matches were played (e.g. only one distinct participant for a 2-player game).")
        print("Elo leaderboard and experiment log were left unchanged.")


if __name__ == "__main__":
    main()
