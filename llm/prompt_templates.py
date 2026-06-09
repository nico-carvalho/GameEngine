"""
Prompt templates for LLM agents.

Each template can be customized per game. The framework uses
Python format strings with {game_name}, {state}, {actions},
{player_id} placeholders.
"""

from __future__ import annotations

STRATEGIC_PROMPT = """You are an expert {game_name} player. You are Player {player_id}.

=== GAME STATE ===
{state}

=== LEGAL ACTIONS ===
{actions}

=== INSTRUCTIONS ===
Analyze the game state carefully. Consider:
1. What is the current score/position?
2. What threats exist from opponents?
3. Which move maximizes your chances of winning?

Respond with ONLY the action number. Example: 3

Your choice:"""


ANALYTICAL_PROMPT = """You are playing {game_name} as Player {player_id}.

Game State:
{state}

Available Moves:
{actions}

First briefly analyze the position (2-3 sentences), then choose your move.
End your response with "ACTION: <number>" where <number> is the move index.

Analysis:"""


CONCISE_PROMPT = """Game: {game_name} | Player: {player_id}

{state}

Moves: {actions}

Pick the best move number:"""


TEMPLATES = {
    "strategic": STRATEGIC_PROMPT,
    "analytical": ANALYTICAL_PROMPT,
    "concise": CONCISE_PROMPT,
}


def get_template(name: str = "strategic") -> str:
    """Get a prompt template by name."""
    return TEMPLATES.get(name, STRATEGIC_PROMPT)
