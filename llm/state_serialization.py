"""
State serialization utilities for LLM agents.

Games can override serialize_state() on the Game class. This module
provides additional utilities for structured serialization.
"""

from __future__ import annotations

from typing import Any

from engine.game import Game


def serialize_for_llm(game: Game, state: Any, player_id: int | None = None) -> str:
    """Serialize game state into an LLM-friendly text format.

    Uses the acting player's observation by default, never full hidden state.
    """
    viewer = game.current_player(state) if player_id is None else player_id
    return game.observation_string(state, viewer)


def format_actions_numbered(game: Game, state: Any) -> str:
    """Format legal actions as a numbered list."""
    actions = game.legal_actions(state)
    lines = []
    for i, action in enumerate(actions):
        lines.append(f"  [{i}] {game.render_action(action)}")
    return "\n".join(lines)
