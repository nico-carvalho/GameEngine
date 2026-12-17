"""Regression coverage from tests/test_cleanup.py at 11ff0c4."""

from __future__ import annotations

import pytest

from rl.learn.common.replay import ReplayBuffer as UniformReplayBuffer
from rl.replay_buffer import ReplayBuffer, Transition


def test_legacy_replay_uses_shared_sampling_order_and_readiness():
    legacy = ReplayBuffer(capacity=3, seed=9, ready_size=2)
    shared = UniformReplayBuffer(capacity=3, seed=9)
    for index in range(5):
        item = Transition(index, index, 0.0, index + 1, False, 0)
        legacy.push(item)
        shared.push(item)
    assert legacy.is_ready
    assert list(legacy) == list(shared)
    assert legacy.sample(2) == shared.sample(2)
    assert legacy.sample(100) == shared.sample(100)
    legacy.clear()
    assert not legacy.is_ready
    with pytest.raises(ValueError, match="capacity"):
        ReplayBuffer(capacity=0)
    with pytest.raises(ValueError, match="batch_size"):
        legacy.sample(0)
