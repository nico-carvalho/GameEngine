"""
CLI tool: Run agent tournaments.

Usage:
    python -m cli.run_tournament --game schotten_totten --agents mcts minimax random --games 50
    python -m cli.run_tournament --game kingdomino --agents mcts heuristic --games 100
"""

from __future__ import annotations

import argparse
from collections import Counter
from typing import Dict, List

from agents.base import Agent
from agents.defaults import TOURNAMENT, create_agent
from agents.tree_search_agent import default_alphabeta_depth
from cli.argparse_common import (
    add_agent_list_arg,
    add_game_arg,
    add_logging_args,
    add_parallel_args,
    add_seed_arg,
    configure_from_args,
)
from experiments.tournament import Tournament
from games.registry import get_game_spec, make_game


def tournament_labels_for_slots(agent_names: List[str]) -> List[str]:
    """Assign a unique Elo/display label to each CLI slot.

    Duplicate agent types (e.g. ``--agents heuristic heuristic``) would
    otherwise collapse into one entry in ``dict[str, Agent]`` and the 2p
    permutation generator would return zero matchups.
    """
    counts = Counter(n.lower() for n in agent_names)
    per_type: Dict[str, int] = {}
    labels: List[str] = []
    for name in agent_names:
        key = name.lower()
        base = create_agent(name, profile=TOURNAMENT).label
        if counts[key] > 1:
            per_type[key] = per_type.get(key, 0) + 1
            labels.append(f"{base} #{per_type[key]}")
        else:
            labels.append(base)
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Run agent tournament")
    add_game_arg(parser)
    add_agent_list_arg(
        parser,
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
    parser.add_argument("--pimc-worlds", type=int, default=1)
    parser.add_argument(
        "--lenient",
        action="store_true",
        help="Allow dirty matches to abort instead of raising engine errors.",
    )
    add_seed_arg(parser)
    add_parallel_args(parser)
    add_logging_args(parser)
    args = parser.parse_args()
    configure_from_args(args)

    spec = get_game_spec(args.game)
    num_players = spec.default_players if args.num_players is None else args.num_players
    if len(args.agents) < num_players:
        parser.error(
            f"--agents needs at least {num_players} competitors for --num-players {num_players}"
        )
    game = make_game(args.game, num_players=num_players, seed=args.seed)

    slot_labels = tournament_labels_for_slots(args.agents)
    agents: Dict[str, Agent] = {}
    for name, lbl in zip(args.agents, slot_labels):
        agents[lbl] = create_agent(name, game=game, label=lbl, profile=TOURNAMENT)

    print(f"\nTournament: {game.name}")
    print(f"Agents: {list(agents.keys())}")
    print(f"Games per matchup: {args.games}")
    if args.parallel:
        print(f"Mode: parallel ({args.workers or 'auto'} workers)")
    print()

    from engine.parallel import GameFactory

    game_factory = GameFactory(args.game, num_players=num_players)
    agent_fcts = {}

    for name, lbl in zip(args.agents, slot_labels):

        def factory(seed=None, agent_name=name, label=lbl):
            return create_agent(
                agent_name,
                game=game,
                label=label,
                profile=TOURNAMENT,
                seed=seed,
            )

        agent_fcts[lbl] = factory

    if args.parallel:
        from engine.parallel import AgentFactory

        agent_fcts = {}
        for name, lbl in zip(args.agents, slot_labels):
            t = name.lower()
            if t == "mcts":
                agent_fcts[lbl] = AgentFactory(
                    "mcts",
                    iterations=TOURNAMENT.mcts_iterations,
                    rollout_truncation_depth=-1,
                    reuse_tree=True,
                    label=lbl,
                )
            elif t == "is_puct":
                agent_fcts[lbl] = AgentFactory(
                    "is_puct",
                    iterations=min(TOURNAMENT.mcts_iterations, 100),
                    rollout_truncation_depth=-1,
                    label=lbl,
                )
            elif t in ("minimax", "alphabeta"):
                agent_fcts[lbl] = AgentFactory(
                    "alphabeta",
                    depth=default_alphabeta_depth(args.game),
                    use_transposition_table=True,
                    label=lbl,
                )
            elif t == "belief_alphabeta":
                agent_fcts[lbl] = AgentFactory(
                    "belief_alphabeta",
                    depth=default_alphabeta_depth(args.game),
                    label=lbl,
                )
            else:
                agent_fcts[lbl] = AgentFactory(t, label=lbl)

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
    result = tournament.run()

    # Update Elo leaderboard and experiment log
    from experiments.leaderboard import EloLeaderboard
    from experiments.logger import ExperimentLogger

    lb = EloLeaderboard(log_dir="logs")
    if result.matches:
        lb.update_from_matches(args.game, result.matches)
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
        print("\nExperiment logged. Elo updated.")
    else:
        print()
        print("No matches were played (e.g. only one distinct participant for a 2-player game).")
        print("Elo leaderboard and experiment log were left unchanged.")


if __name__ == "__main__":
    main()
