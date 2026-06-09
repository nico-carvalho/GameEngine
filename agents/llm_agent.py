"""LLM-based agent that uses language models to play board games.

The agent serializes game state into a prompt, sends it to an LLM API,
parses the response into a legal action, with retry logic for invalid moves.
"""

from __future__ import annotations

import re
from typing import Any, Callable, List, Optional

from agents.base import Agent
from engine.game import Game


class LLMAgent(Agent):
    """Agent that uses a Large Language Model to select actions.

    Args:
        llm_fn: Callable(prompt: str) -> str. The LLM API wrapper.
        prompt_template: Optional custom prompt template string with
            {state}, {actions}, {player_id} placeholders.
        max_retries: Maximum retries on invalid action parsing.
    """

    def __init__(
        self,
        llm_fn: Optional[Callable[[str], str]] = None,
        prompt_template: Optional[str] = None,
        max_retries: int = 3,
        label: Optional[str] = None,
    ) -> None:
        super().__init__(label=label or "LLM")
        self._llm_fn = llm_fn
        self._prompt_template = prompt_template or DEFAULT_PROMPT
        self.max_retries = max_retries

    def select_action(self, game: Game, state: Any) -> Any:
        if self._llm_fn is None:
            raise RuntimeError(
                "LLMAgent requires an llm_fn. Configure it with an API wrapper."
            )

        actions = game.legal_actions(state)
        if not actions:
            return None
        if len(actions) == 1:
            return actions[0]

        player_id = game.current_player(state)
        state_str = game.observation_string(state, player_id)
        actions_str = "\n".join(
            f"  [{i}] {game.render_action(a)}" for i, a in enumerate(actions)
        )

        for _attempt in range(self.max_retries):
            prompt = self._prompt_template.format(
                state=state_str,
                actions=actions_str,
                player_id=player_id,
                game_name=game.name,
            )

            response = self._llm_fn(prompt)
            action = self._parse_response(response, actions, game, state)
            if action is not None:
                return action

        import random
        return random.choice(actions)

    def _parse_response(
        self, response: str, actions: List[Any], game: Game, state: Any
    ) -> Optional[Any]:
        text = response.strip()

        match = re.search(r"\[?(\d+)\]?", text)
        if match:
            idx = int(match.group(1))
            if 0 <= idx < len(actions):
                return actions[idx]

        parsed = game.parse_action(state, text)
        if parsed is not None and parsed in actions:
            return parsed

        return None


DEFAULT_PROMPT = """You are playing {game_name} as Player {player_id}.

Current game state:
{state}

Legal actions:
{actions}

Choose the best action by responding with ONLY the action number (e.g. "3").
Think about which move gives the best strategic advantage.

Your choice:"""
