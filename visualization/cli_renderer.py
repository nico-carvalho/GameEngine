"""
CLI rendering for game visualization.

Provides text-based rendering of game states and match playback
for terminal-based interaction.
"""

from __future__ import annotations

from typing import Any

from engine.environment import MatchResult
from engine.game import Game


class CLIRenderer:
    """Text-based game state renderer."""

    def __init__(self, game: Game, use_color: bool = True) -> None:
        self.game = game
        self.use_color = use_color

    def render(self, state: Any) -> None:
        """Print the current game state."""
        print(self.game.render_state(state))

    def render_action(self, action: Any, player_id: int) -> None:
        """Print an action taken by a player."""
        text = self.game.render_action(action)
        print(f"  Player {player_id}: {text}")

    def render_separator(self) -> None:
        print("=" * 60)

    def render_result(self, result: MatchResult) -> None:
        """Print match result summary."""
        self.render_separator()
        print(f"  Game: {result.game_name}")
        print(f"  Turns: {result.num_turns}")
        print(f"  Time: {result.total_time_sec:.2f}s")
        print()
        winner = result.winner
        solo_loss = len(result.rewards) == 1 and winner is None
        top_reward = None
        if result.terminated_cleanly and not solo_loss:
            top_reward = max(result.rewards.values(), default=None)
        for pid, reward in sorted(result.rewards.items()):
            label = result.agent_labels.get(pid, f"Player {pid}")
            marker = " [top reward]" if reward == top_reward else ""
            print(f"  P{pid} ({label}): reward={reward:.2f}{marker}")
        if result.terminal_reason:
            print(f"  Terminal reason: {result.terminal_reason}")
        if not result.terminated_cleanly:
            print(f"\n  Result: Aborted ({result.abort_reason or 'unknown reason'})")
        elif winner is not None:
            label = result.agent_labels.get(winner, f"Player {winner}")
            print(f"\n  Winner: P{winner} ({label})")
        elif solo_loss:
            print("\n  Result: Loss")
        else:
            print("\n  Result: Draw")
        self.render_separator()


class MatchPlayback:
    """Step-by-step match replayer for CLI."""

    def __init__(self, game: Game) -> None:
        self.game = game
        self.renderer = CLIRenderer(game)

    def replay(self, result: MatchResult, step_by_step: bool = False) -> None:
        """Replay a recorded match."""
        state = self.game.initial_state()
        self.renderer.render_separator()
        print(f"  Replaying: {result.game_name}")
        print(f"  Agents: {result.agent_labels}")
        self.renderer.render_separator()

        for move in result.moves:
            if step_by_step:
                self.renderer.render(state)
                self.renderer.render_action(move.action, move.player_id)
                input("  Press Enter for next move...")

            self.game.apply_action(state, move.action)

        print("\nFinal state:")
        self.renderer.render(state)
        self.renderer.render_result(result)
