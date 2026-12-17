"""
CLI tool: Train RL agents via self-play.

Usage:
    python -m cli.train_rl --game schotten_totten --iterations 100
"""

from __future__ import annotations

import argparse
import random
from dataclasses import fields

from agents.random_agent import RandomAgent
from cli.argparse_common import add_game_arg, add_seed_arg
from engine.seeds import resolve_seed
from games.registry import get_game_spec, make_game
from rl.contracts import SelfPlayRequest
from rl.registry import get_learner
from rl.replay_buffer import ReplayBuffer
from rl.training_loop import TrainingLoop


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RL agent via self-play")
    add_game_arg(parser)
    parser.add_argument("--iterations", "-i", type=int, default=100)
    parser.add_argument("--games-per-iter", type=int, default=50)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=None,
        help="Heuristic-guided iterations before switching to model self-play.",
    )
    parser.add_argument("--train-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--replay-capacity", type=int, default=100_000)
    parser.add_argument("--exploration", type=float, default=0.10)
    parser.add_argument("--policy-temperature", type=float, default=0.75)
    parser.add_argument("--eval-games", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from checkpoint-dir/four_in_a_row/latest.pt.",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Continue from a specific .pt checkpoint.",
    )
    add_seed_arg(parser)
    args = parser.parse_args()

    learner = get_learner(args.game)
    if learner.self_play is not None:
        request = SelfPlayRequest(
            **{f.name: getattr(args, f.name) for f in fields(SelfPlayRequest)}
        )
        print(f"\nRL Training: {get_game_spec(args.game).display_name}")
        print(f"Iterations: {args.iterations}")
        print(f"Games per iteration: {args.games_per_iter}")
        if args.resume or args.resume_from:
            print("Warm start. Replay and local bootstrap schedule restart.")
        run = learner.self_play(request)
        for row in run.history:
            print(
                f"Iter {row['iteration']}/{args.iterations} | "
                f"Source: {row['source']} | "
                f"Games: {row['total_games']} | "
                f"Buffer: {row['buffer_size']} | "
                f"Loss: {row['loss']:.4f} | "
                f"Policy: {row['policy_loss']:.4f} | "
                f"Value: {row['value_loss']:.4f}"
            )
        print(f"\nTraining complete. Latest model: {run.latest}")
        return

    args.seed = resolve_seed(args.seed)
    print(f"Master seed: {args.seed}")
    game = make_game(args.game, seed=args.seed)
    agent_seeds = random.Random(args.seed)

    def agent_factory() -> RandomAgent:
        return RandomAgent(seed=agent_seeds.getrandbits(32))

    def train_fn(buffer: ReplayBuffer) -> dict[str, float]:
        # Collection demonstration: no model optimizer is configured.
        return {"buffer_size": len(buffer)}

    training = TrainingLoop(
        game=game,
        agent_factory=agent_factory,
        train_fn=train_fn,
        iterations=args.iterations,
        games_per_iteration=args.games_per_iter,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
    )

    print(f"\nSelf-play data collection demo: {game.name} (no model training)")
    print(f"Iterations: {args.iterations}")
    print(f"Games per iteration: {args.games_per_iter}")
    print()

    history = training.run(verbose=True)
    print(f"\nData collection complete. {len(history)} iterations; no model was trained.")


if __name__ == "__main__":
    main()
