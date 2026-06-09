"""Human agent: prompts the user via CLI to select an action."""

from __future__ import annotations

from typing import Any, Optional

from agents.base import Agent
from engine.game import Game


class HumanAgent(Agent):
    """Interactive CLI agent for human players."""

    def __init__(self, label: Optional[str] = None) -> None:
        super().__init__(label=label or "Human")

    def select_action(self, game: Game, state: Any) -> Any:
        actions = game.legal_actions(state)
        if not actions:
            return None

        player_id = game.current_player(state)
        print(f"\n{'='*60}")
        print(f"  Player {player_id}'s turn ({self.label})")
        print(f"{'='*60}")
        print(game.render_state(state))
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
                print("\n  Game aborted.")
                return None
