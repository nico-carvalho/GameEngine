"""Regression coverage from tests/test_cleanup.py at 11ff0c4."""

from __future__ import annotations

import pytest

from agents.random_agent import RandomAgent
from rl.replay_buffer import ReplayBuffer


def test_linear_q_package_imports_and_trains_with_shared_feature_schema():
    from rl.learn.common.encoding import FEATURE_NAMES
    from rl.learn.linear import LinearQConfig, train_linear_q

    first = train_linear_q(LinearQConfig(rows=4, cols=4, episodes=3, seed=8))
    second = train_linear_q(LinearQConfig(rows=4, cols=4, episodes=3, seed=8))
    assert tuple(first.weights) == FEATURE_NAMES
    assert first.weights == second.weights
    assert any(value != 0 for value in first.weights.values())


def test_search_teacher_constructor_error_is_not_retried():
    from rl.search_data import _build_agent

    calls = []

    def broken(player_id=0):
        calls.append(player_id)
        raise TypeError("teacher constructor failed")

    with pytest.raises(TypeError, match="teacher constructor failed"):
        _build_agent(broken, 1)
    assert calls == [1]


def test_self_play_repeats_chance_and_agent_traces_with_seed():
    from games.schotten_totten.game import SchottenTottenGame
    from rl.self_play import SelfPlayRunner

    def collect():
        buffer = ReplayBuffer(seed=12)
        game = SchottenTottenGame(seed=12)
        runner = SelfPlayRunner(
            game,
            lambda: RandomAgent(seed=13),
            buffer,
            games_per_iteration=2,
            seed=14,
        )
        runner.run_iteration()
        return [
            (
                game.serialize_state(item.state),
                item.action,
                item.reward,
                game.serialize_state(item.next_state),
                item.done,
            )
            for item in buffer
        ]

    first = collect()
    assert first
    assert first == collect()
