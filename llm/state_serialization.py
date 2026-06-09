"""
State serialization utilities for LLM agents.

Games can override serialize_state() on the Game class. This module
provides additional utilities for structured serialization.
"""

from __future__ import annotations

from typing import Any

from engine.game import Game


def serialize_for_llm(game: Game, state: Any) -> str:
    """Serialize game state into an LLM-friendly text format.

    Uses the game's built-in serialization, with optional formatting.
    """
    return game.serialize_state(state)


def format_actions_numbered(game: Game, state: Any) -> str:
    """Format legal actions as a numbered list."""
    actions = game.legal_actions(state)
    lines = []
    for i, action in enumerate(actions):
        lines.append(f"  [{i}] {game.render_action(action)}")
    return "\n".join(lines)
