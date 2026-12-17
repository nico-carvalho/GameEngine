import math

import pytest

from games.registry import make_game
from rl.learn.alphazero.mcts import mcts_visit_policy, neural_leaf_value_fn
from rl.replay_buffer import ReplayBuffer
from rl.self_play import SelfPlayRunner


def test_hidden_collection_samples_and_reseeds(monkeypatch):
    game = make_game("schotten_totten", seed=3)
    initial = game.initial_state_for_seed
    deals = []

    def record(seed):
        s = initial(seed)
        deals.append(tuple(s.hands[1]))
        return s

    monkeypatch.setattr(game, "initial_state_for_seed", record)
    seen = []

    class Spy:
        def select_action(self, g, s):
            seen.append(tuple(s.hands[1]))

    for _ in range(2):
        report = SelfPlayRunner(
            game, Spy, ReplayBuffer(20), games_per_iteration=2, seed=8
        ).run_iteration()
        assert report["aborted"] == 2 and report["completed"] == 0
    assert deals[0] != deals[1] and deals[:2] == deals[2:]
    assert seen[:2] == seen[2:] and all(a != b for a, b in zip(deals, seen, strict=True))


def test_leaf_evaluates_only_actor():
    game = make_game("four_in_a_row")
    s = game.initial_state()
    game.apply_action(s, 2)
    calls = []

    def value(g, state, p):
        calls.append(p)
        return 0.6

    leaf = neural_leaf_value_fn(value)
    assert leaf(game, s) == pytest.approx({1: 0.8, 0: 0.2})
    assert calls == [1]
    for move in [3, 2, 3, 2, 3, 2]:
        game.apply_action(s, move)
    assert leaf(game, s) == game.rewards(s)
    assert calls == [1]


@pytest.mark.slow
def test_small_visit_temperature():
    g = make_game("four_in_a_row")
    for temp in [0.0001, 0, 1, 1000]:
        p = mcts_visit_policy(g, g.initial_state(), temperature=temp, iterations=24, seed=6)
        assert all(math.isfinite(x) and x >= 0 for x in p) and sum(p) == pytest.approx(1)
    for temp in [math.inf, math.nan, -1]:
        with pytest.raises(ValueError):
            mcts_visit_policy(g, g.initial_state(), temperature=temp, iterations=1)


@pytest.mark.slow
@pytest.mark.torch
def test_dqn_caps_have_no_terminal_mean():
    pytest.importorskip("torch")
    from rl.learn.dqn.dqn import DQNConfig, train_dqn

    m = train_dqn(DQNConfig(episodes=3, seed=9, max_steps_per_episode=1))
    assert m.avg_value_player0 is None
    assert (m.episodes, m.completed, m.truncated) == (3, 0, 3)
