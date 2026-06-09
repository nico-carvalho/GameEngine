"""
Training loop for RL self-play.

Orchestrates the full pipeline:
  self-play → collect transitions → train network → update agent → repeat
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from engine.game import Game
from rl.replay_buffer import ReplayBuffer
from rl.self_play import SelfPlayRunner


class TrainingLoop:
    """Orchestrates the RL training cycle.

    Args:
        game: The game to train on.
        agent_factory: Creates agents for self-play.
        train_fn: Callable(buffer) -> metrics. Trains the model on buffer data.
        eval_fn: Optional callable() -> metrics. Evaluates current performance.
        iterations: Number of train iterations.
        games_per_iteration: Self-play games per iteration.
        buffer_capacity: Replay buffer size.
        checkpoint_dir: Where to save checkpoints.
    """

    def __init__(
        self,
        game: Game,
        agent_factory: Callable,
        train_fn: Callable[[ReplayBuffer], Dict[str, float]],
        eval_fn: Optional[Callable[[], Dict[str, float]]] = None,
        iterations: int = 100,
        games_per_iteration: int = 50,
        buffer_capacity: int = 100_000,
        checkpoint_dir: Optional[str] = None,
    ) -> None:
        self.game = game
        self.agent_factory = agent_factory
        self.train_fn = train_fn
        self.eval_fn = eval_fn
        self.iterations = iterations
        self.buffer = ReplayBuffer(capacity=buffer_capacity)
        self.self_play = SelfPlayRunner(
            game, agent_factory, self.buffer, games_per_iteration
        )
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.history: List[Dict[str, Any]] = []

    def run(self, verbose: bool = True) -> List[Dict[str, Any]]:
        """Execute the full training loop."""
        if self.checkpoint_dir:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        for i in range(self.iterations):
            # Phase 1: Self-play
            sp_stats = self.self_play.run_iteration()

            # Phase 2: Training
            train_metrics: Dict[str, float] = {}
            if self.buffer.is_ready:
                train_metrics = self.train_fn(self.buffer)

            # Phase 3: Evaluation
            eval_metrics: Dict[str, float] = {}
            if self.eval_fn and (i + 1) % 10 == 0:
                eval_metrics = self.eval_fn()

            record = {
                "iteration": i + 1,
                "self_play": sp_stats,
                "training": train_metrics,
                "evaluation": eval_metrics,
            }
            self.history.append(record)

            if verbose:
                print(
                    f"Iter {i + 1}/{self.iterations} | "
                    f"Games: {sp_stats['total_games']} | "
                    f"Buffer: {sp_stats['buffer_size']} | "
                    f"Train loss: {train_metrics.get('loss', 'N/A')}"
                )

            if self.checkpoint_dir and (i + 1) % 25 == 0:
                self._save_checkpoint(i + 1)

        return self.history

    def _save_checkpoint(self, iteration: int) -> None:
        if not self.checkpoint_dir:
            return
        path = self.checkpoint_dir / f"training_history_{iteration}.json"
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2, default=str)
