"""
CLI tool: Train RL agents via self-play.

Usage:
    python -m cli.train_rl --game schotten_totten --iterations 100
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from agents.random_agent import RandomAgent
from cli.argparse_common import add_game_arg, add_seed_arg
from engine.seeds import resolve_seed
from games.registry import make_game
from rl.four_in_a_row_cnn import FourInARowTrainingConfig, train_four_in_a_row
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

    if args.game == "four_in_a_row":
        bootstrap_iterations = (
            args.bootstrap_iterations
            if args.bootstrap_iterations is not None
            else min(10, args.iterations)
        )
        config = FourInARowTrainingConfig(
            iterations=args.iterations,
            games_per_iteration=args.games_per_iter,
            bootstrap_iterations=bootstrap_iterations,
            train_steps=args.train_steps,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            replay_capacity=args.replay_capacity,
            exploration=args.exploration,
            policy_temperature=args.policy_temperature,
            eval_games=args.eval_games,
            save_every=args.save_every,
            checkpoint_dir=args.checkpoint_dir,
            resume_from=(
                args.resume_from
                or (
                    str(Path(args.checkpoint_dir) / "four_in_a_row" / "latest.pt")
                    if args.resume
                    else None
                )
            ),
            seed=args.seed,
        )
        print("\nRL Training: 4 in a Row")
        print(f"Iterations: {args.iterations}")
        print(f"Games per iteration: {args.games_per_iter}")
        print(f"Heuristic bootstrap iterations: {bootstrap_iterations}")
        print(f"Checkpoint dir: {Path(args.checkpoint_dir) / 'four_in_a_row'}")
        if config.resume_from:
            print(
                f"Warm start from {config.resume_from}. Replay and local bootstrap schedule restart."
            )
        print()

        history = train_four_in_a_row(config)
        for row in history:
            print(
                f"Iter {row['iteration']}/{args.iterations} | "
                f"Source: {row['source']} | "
                f"Games: {row['total_games']} | "
                f"Buffer: {row['buffer_size']} | "
                f"Loss: {row['loss']:.4f} | "
                f"Policy: {row['policy_loss']:.4f} | "
                f"Value: {row['value_loss']:.4f}"
            )
        print(
            f"\nTraining complete. Latest model: {Path(args.checkpoint_dir) / 'four_in_a_row' / 'latest.pt'}"
        )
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
