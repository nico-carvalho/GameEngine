"""Play a series against a GUI agent without updating Elo."""

import argparse

from agents.defaults import AgentRequest
from agents.human_agent import HumanAgent, HumanCancelled
from cli.argparse_common import add_agent_list_arg, add_game_arg, add_seed_arg
from experiments.arena import AgentFactory, play_series
from experiments.parallel import GameFactory
from games.registry import get_game_spec


def _seat(name: str) -> AgentFactory:
    return HumanAgent if name == "human" else AgentRequest(name, "arena")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_game_arg(parser)
    add_agent_list_arg(
        parser,
        include_human=True,
        help_text="Candidate then opponent. Use human for interactive play.",
    )
    add_seed_arg(parser)
    parser.add_argument("--games", "-n", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=10_000)
    parser.add_argument("--num-players", type=int)
    parser.add_argument("--pimc-worlds", type=int)
    args = parser.parse_args()
    if len(args.agents) != 2 or args.agents.count("human") > 1:
        parser.error("--agents requires two names, at most one human")
    candidate, opponent = args.agents
    spec = get_game_spec(args.game)
    count = spec.default_players if args.num_players is None else args.num_players
    if not spec.min_players <= count <= spec.max_players:
        parser.error(f"{args.game} supports {spec.min_players}-{spec.max_players} players")
    if opponent == "human" and count > 2:
        parser.error("Use human as the candidate when the opponent fills multiple seats")
    if (
        args.games < 1
        or args.max_turns < 1
        or (args.pimc_worlds is not None and args.pimc_worlds < 1)
    ):
        parser.error("Games, turns and worlds must be positive")
    try:
        result = play_series(
            GameFactory(args.game, num_players=count),
            _seat(candidate),
            _seat(opponent),
            games=args.games,
            max_turns=args.max_turns,
            seed=args.seed,
            pimc_worlds=args.pimc_worlds,
        )
    except HumanCancelled as exc:
        print(f"\n{exc}")
        return
    print(f"{spec.display_name} | {candidate} vs {opponent} | seed {result.metadata['seed']}")
    print(
        f"{candidate} | {result.wins} wins | {result.draws} draws | {result.losses} losses | {result.clean_games}/{result.games} clean"
    )


if __name__ == "__main__":
    main()
