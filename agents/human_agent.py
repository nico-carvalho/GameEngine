"""Human agent: prompts the user via CLI to select an action."""

from __future__ import annotations

from typing import Any

from agents.base import Agent
from engine.game import Game


class HumanCancelled(Exception):
    """The player ended interactive input before submitting an action."""


class HumanAgent(Agent):
    """Interactive CLI agent for human players."""

    def __init__(self, label: str | None = None) -> None:
        super().__init__(label=label or "Human")

    @property
    def handles_imperfect_information(self) -> bool:
        """Prompt once using only the player's observation and legal moves."""
        return True

    def select_action(self, game: Game, state: Any) -> Any:
        actions = game.legal_actions(state)
        if not actions:
            return None

        player_id = game.current_player(state)
        print(f"\n{'=' * 60}")
        print(f"  Player {player_id}'s turn ({self.label})")
        print(f"{'=' * 60}")
        print(game.observation_string(state, player_id))
        print()
        print("Legal actions:")
        for i, action in enumerate(actions):
            print(f"  [{i}] {game.render_action(action)}")
        print()

        while True:
            try:
                raw = input("Choose action number> ").strip()
                idx = int(raw)
                if 0 <= idx < len(actions):
                    return actions[idx]
                print(f"  Invalid: must be 0–{len(actions) - 1}")
            except ValueError:
                print("  Please enter a number.")
            except (EOFError, KeyboardInterrupt):
                raise HumanCancelled("Game cancelled.") from None
