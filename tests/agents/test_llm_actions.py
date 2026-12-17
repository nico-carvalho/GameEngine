"""Regression coverage from tests/test_cleanup.py at 11ff0c4."""

from __future__ import annotations

import pytest

from agents.llm_agent import LLMAgent
from games.four_in_a_row.game import FourInARowGame
from llm.state_serialization import serialize_for_llm


@pytest.mark.parametrize(
    "response",
    ["Player 0: [2]", "I considered 3 moves; choose [1].", "[2] or [3]", "[2", "2]", "-1", "7"],
)
def test_llm_rejects_ambiguous_or_invalid_numbers(response):
    assert LLMAgent(llm_fn=lambda _: response)._parse_response(response, list(range(7))) is None


@pytest.mark.parametrize("response", ["2", "[2]", "  [2]\n"])
def test_llm_accepts_complete_action_number(response):
    assert LLMAgent(llm_fn=lambda _: response)._parse_response(response, list(range(7))) == 2


def test_llm_retries_invalid_response_and_uses_seeded_fallback():
    replies = iter(["Player 0: [2]", "[2]"])
    game = FourInARowGame()
    state = game.initial_state()
    assert LLMAgent(llm_fn=lambda _: next(replies)).select_action(game, state) == 2
    first = LLMAgent(llm_fn=lambda _: "ambiguous", max_retries=1, seed=31)
    second = LLMAgent(llm_fn=lambda _: "ambiguous", max_retries=1, seed=31)
    assert [first.select_action(game, state) for _ in range(20)] == [
        second.select_action(game, state) for _ in range(20)
    ]


def test_llm_serializer_uses_observation_not_full_hidden_state():
    from games.schotten_totten.game import SchottenTottenGame

    game = SchottenTottenGame(seed=17)
    state = game.initial_state()
    assert serialize_for_llm(game, state) == game.observation_string(
        state, game.current_player(state)
    )
    assert serialize_for_llm(game, state, 1) == game.observation_string(state, 1)
