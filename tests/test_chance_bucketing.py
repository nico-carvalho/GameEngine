"""Contract tests for ``bucket_outcomes`` and each game's override.

The framework relies on two invariants at every chance node:

1. ``chance_outcomes_bucketed`` probabilities sum to the same total as
   ``chance_outcomes`` (normally 1.0, but the helper must preserve *any*
   valid distribution so future non-uniform chance nodes still work).
2. Every bucket representative is a real action — i.e. a member of
   ``chance_outcomes(state)`` — since Star1 and MCTS will later call
   ``apply_action`` with it.

A violation of either invariant silently biases expectimax backups and
MCTS rollouts, so these tests act as guard rails for future chance
implementations.
"""

from __future__ import annotations

import random

import pytest

from engine.game import bucket_outcomes
from games.registry import get_game_keys, make_game

EPS = 1e-9


# ---------------------------------------------------------------------------
# Pure helper tests
# ---------------------------------------------------------------------------


def test_bucket_outcomes_preserves_total_probability():
    raw = [("a", 0.1), ("b", 0.4), ("c", 0.5)]
    out = bucket_outcomes(raw, key=lambda x: x)
    assert pytest.approx(sum(p for _, p in out)) == 1.0


def test_bucket_outcomes_merges_by_key():
    raw = [
        (("DRAW", (1, "red")), 1 / 6),
        (("DRAW", (1, "blue")), 1 / 6),
        (("DRAW", (2, "red")), 1 / 6),
        (("DRAW", (3, "red")), 1 / 6),
        (("DRAW", (3, "blue")), 1 / 6),
        (("DRAW", (3, "green")), 1 / 6),
    ]
    buckets = bucket_outcomes(raw, key=lambda action: action[1][0])
    assert len(buckets) == 3
    by_value = {action[1][0]: prob for action, prob in buckets}
    assert pytest.approx(by_value[1]) == 2 / 6
    assert pytest.approx(by_value[2]) == 1 / 6
    assert pytest.approx(by_value[3]) == 3 / 6


def test_bucket_outcomes_representative_is_first_seen():
    raw = [("x", 0.25), ("y", 0.25), ("x", 0.5)]
    out = bucket_outcomes(raw, key=lambda s: s)
    assert out[0] == ("x", 0.75)
    assert out[1] == ("y", 0.25)


def test_bucket_outcomes_handles_empty_input():
    assert bucket_outcomes([], key=lambda s: s) == []


def test_bucket_outcomes_preserves_non_uniform_distribution():
    raw = [("a", 0.7), ("b", 0.2), ("b", 0.1)]
    out = bucket_outcomes(raw, key=lambda s: s)
    by_key = dict(out)
    assert pytest.approx(by_key["a"]) == 0.7
    assert pytest.approx(by_key["b"]) == 0.3


# ---------------------------------------------------------------------------
# Per-game contract tests
# ---------------------------------------------------------------------------


def _reach_chance_state(game, state, max_steps: int = 300):
    """Advance with random legal/chance actions until a chance node is reached."""
    import random

    rng = random.Random(12345)
    for _ in range(max_steps):
        if game.is_terminal(state):
            return None
        if game.is_chance_node(state):
            return state
        actions = game.legal_actions(state)
        if not actions:
            return None
        game.apply_action(state, rng.choice(actions))
    return None


@pytest.mark.parametrize("game_key", get_game_keys())
def test_bucketed_matches_raw_total_probability(game_key):
    """Bucketed and raw chance distributions must sum to the same total."""
    game = make_game(game_key, seed=7)
    state = game.initial_state()
    chance_state = _reach_chance_state(game, state)
    if chance_state is None:
        pytest.skip(f"{game_key}: no chance node reached from initial state")

    raw = game.chance_outcomes(chance_state)
    bucketed = game.chance_outcomes_bucketed(chance_state)
    raw_total = sum(p for _, p in raw)
    bucketed_total = sum(p for _, p in bucketed)

    assert abs(raw_total - bucketed_total) < EPS, (
        f"{game_key}: bucketed total {bucketed_total} != raw total {raw_total}"
    )


@pytest.mark.parametrize("game_key", get_game_keys())
def test_bucketed_representatives_are_real_outcomes(game_key):
    """Every bucket representative must be a member of the raw outcomes."""
    game = make_game(game_key, seed=11)
    state = game.initial_state()
    chance_state = _reach_chance_state(game, state)
    if chance_state is None:
        pytest.skip(f"{game_key}: no chance node reached from initial state")

    raw_actions = {a for a, _ in game.chance_outcomes(chance_state)}
    bucketed = game.chance_outcomes_bucketed(chance_state)

    for action, _ in bucketed:
        assert action in raw_actions, (
            f"{game_key}: bucket representative {action!r} is not a "
            f"legal raw chance outcome"
        )


@pytest.mark.parametrize("game_key", get_game_keys())
def test_bucketed_count_does_not_exceed_raw(game_key):
    """Bucketing can never *increase* the number of outcomes."""
    game = make_game(game_key, seed=17)
    state = game.initial_state()
    chance_state = _reach_chance_state(game, state)
    if chance_state is None:
        pytest.skip(f"{game_key}: no chance node reached from initial state")

    raw = game.chance_outcomes(chance_state)
    bucketed = game.chance_outcomes_bucketed(chance_state)
    assert len(bucketed) <= len(raw)


@pytest.mark.parametrize("game_key", get_game_keys())
def test_direct_chance_sampler_returns_raw_outcome(game_key):
    """The fast sampler must preserve exact raw chance-action legality."""
    game = make_game(game_key, seed=19)
    state = game.initial_state()
    chance_state = _reach_chance_state(game, state)
    if chance_state is None:
        pytest.skip(f"{game_key}: no chance node reached from initial state")

    action = game.sample_chance_action(chance_state, random.Random(1))
    raw_actions = {a for a, _ in game.chance_outcomes(chance_state)}
    assert action in raw_actions
