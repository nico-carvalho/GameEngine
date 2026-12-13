"""
Self-play training pipeline for reinforcement learning.

Runs games where an agent plays against itself (or previous versions),
collecting transitions for policy/value network training.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from engine.environment import MatchResult
from engine.game import Game, GameType
from engine.seeds import call_seeded_factory, derive_seed, resolve_seed
from rl.replay_buffer import ReplayBuffer, Transition


class SelfPlayRunner:
    """Generates training data through self-play games.

    Args:
        game: The game to play.
        agent_factory: Callable() -> Agent. Creates agents for each game.
        buffer: Replay buffer to store transitions.
        games_per_iteration: Number of self-play games per training iteration.
    """

    def __init__(
        self,
        game: Game,
        agent_factory: Callable,
        buffer: ReplayBuffer,
        games_per_iteration: int = 100,
        max_steps: int = 10_000,
        seed: int | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        self.seed = resolve_seed(seed)
        self.max_steps = max_steps
        self.game = game
        self.agent_factory = agent_factory
        self.buffer = buffer
        self.games_per_iteration = games_per_iteration
        self.total_games: int = 0
        self.history: list[dict[str, Any]] = []

    def run_iteration(self) -> dict[str, Any]:
        """Run one iteration of self-play games and collect transitions.

        Returns statistics about the iteration.
        """
        wins: dict[int, int] = {}
        total_moves = completed = 0

        for _ in range(self.games_per_iteration):
            seed = derive_seed(self.seed, f"self-play:v2:{self.total_games}")
            agents = [
                call_seeded_factory(self.agent_factory, derive_seed(seed, f"agent:{seat}"))
                for seat in range(self.game.num_players)
            ]
            result = self._play_and_collect(agents, seed)
            completed += int(result.score_eligible)
            total_moves += result.num_turns

            winner = result.winner
            if winner is not None:
                wins[winner] = wins.get(winner, 0) + 1

            self.total_games += 1

        stats = {
            "games": self.games_per_iteration,
            "total_games": self.total_games,
            "completed": completed,
            "aborted": self.games_per_iteration - completed,
            "total_moves": total_moves,
            "buffer_size": len(self.buffer),
            "wins": wins,
        }
        self.history.append(stats)
        return stats

    def _play_and_collect(self, agents: list[Any], seed: int) -> MatchResult:
        """Play a game and store transitions in the buffer."""
        state = self.game.initial_state_for_seed(derive_seed(seed, "deal"))
        chance = random.Random(derive_seed(seed, "chance"))
        worlds = random.Random(derive_seed(seed, "world"))
        hidden = GameType.IMPERFECT_INFORMATION in self.game.game_type
        states_actions: list[tuple[Any, Any, int, Any]] = []

        steps = 0
        abort_reason = None
        while not self.game.is_terminal(state):
            if steps >= self.max_steps:
                abort_reason = "max_steps_exceeded"
                break
            steps += 1
            if self.game.is_chance_node(state):
                action = self.game.sample_chance_action(state, chance)
                self.game.apply_action(state, action)
                continue

            pid = self.game.current_player(state)
            agent = agents[pid]

            # A single sampled world is enough for the collection demo.
            # Neither a policy nor a stored transition gets the private deal.
            before = (
                self.game.sample_determinization(state, pid, worlds)
                if hidden
                else self.game.clone_state(state)
            )
            action = agent.select_action(self.game, self.game.clone_state(before))
            if action is None or action not in self.game.legal_actions(state):
                abort_reason = "illegal_action"
                break

            self.game.apply_action(state, action)
            if hidden:
                after = self.game.clone_state(before)
                self.game.apply_action(after, action)
            else:
                after = self.game.clone_state(state)
            states_actions.append((before, action, pid, after))

        reason = self.game.terminal_reason(state) if self.game.is_terminal(state) else None
        if self.game.is_terminal(state) and reason not in {"max_turns_exceeded", "max_game_length"}:
            rewards = self.game.rewards(state)
            for i, (before, action, pid, after) in enumerate(states_actions):
                self.buffer.push(
                    Transition(
                        state=before,
                        action=action,
                        reward=rewards.get(pid, 0.0),
                        next_state=after,
                        done=(i == len(states_actions) - 1),
                        player_id=pid,
                    )
                )

        env_result = MatchResult(
            game_name=self.game.name,
            rewards=self.game.rewards(state) if self.game.is_terminal(state) else {},
            num_turns=len(states_actions),
            terminated_cleanly=self.game.is_terminal(state),
            abort_reason=abort_reason,
            terminal_reason=reason,
        )
        return env_result
