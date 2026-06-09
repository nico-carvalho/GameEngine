"""
Self-play training pipeline for reinforcement learning.

Runs games where an agent plays against itself (or previous versions),
collecting transitions for policy/value network training.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

from engine.environment import MatchResult
from engine.game import Game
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
    ) -> None:
        self.game = game
        self.agent_factory = agent_factory
        self.buffer = buffer
        self.games_per_iteration = games_per_iteration
        self.total_games: int = 0
        self.history: List[Dict[str, Any]] = []

    def run_iteration(self) -> Dict[str, Any]:
        """Run one iteration of self-play games and collect transitions.

        Returns statistics about the iteration.
        """
        wins: Dict[int, int] = {}
        total_moves = 0

        for _ in range(self.games_per_iteration):
            agents = [self.agent_factory() for _ in range(self.game.num_players)]
            result = self._play_and_collect(agents)
            total_moves += result.num_turns

            winner = result.winner
            if winner is not None:
                wins[winner] = wins.get(winner, 0) + 1

            self.total_games += 1

        stats = {
            "games": self.games_per_iteration,
            "total_games": self.total_games,
            "total_moves": total_moves,
            "buffer_size": len(self.buffer),
            "wins": wins,
        }
        self.history.append(stats)
        return stats

    def _play_and_collect(self, agents: List[Any]) -> MatchResult:
        """Play a game and store transitions in the buffer."""
        import random as _rng
        state = self.game.initial_state()
        states_actions: List[Tuple[Any, Any, int]] = []

        while not self.game.is_terminal(state):
            if self.game.is_chance_node(state):
                outcomes = self.game.chance_outcomes(state)
                action = outcomes[_rng.randrange(len(outcomes))][0]
                self.game.apply_action(state, action)
                continue

            pid = self.game.current_player(state)
            agent = agents[pid]

            action = agent.select_action(self.game, state)
            if action is None:
                break

            states_actions.append((None, action, pid))
            self.game.apply_action(state, action)

        if self.game.is_terminal(state):
            rewards = self.game.rewards(state)
            for i, (_, action, pid) in enumerate(states_actions):
                self.buffer.push(Transition(
                    state=None,  # placeholder
                    action=action,
                    reward=rewards.get(pid, 0.0),
                    next_state=None,
                    done=(i == len(states_actions) - 1),
                    player_id=pid,
                ))

        env_result = MatchResult(
            game_name=self.game.name,
            rewards=self.game.rewards(state) if self.game.is_terminal(state) else {},
            num_turns=len(states_actions),
        )
        return env_result
