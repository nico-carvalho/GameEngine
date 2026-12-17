"""Check the public search entry points across the extracted modules."""

import pytest

from algorithms.minimax import alphabeta_root_scores, search
from algorithms.minimax.chance import ChanceSampling
from algorithms.minimax.control import _SearchControl, _SearchTimeout
from games.registry import make_game


def test_search_imports_and_seeded_chance_stream():
    assert search.ChanceSampling is ChanceSampling
    assert search._SearchControl is _SearchControl
    assert search._SearchTimeout is _SearchTimeout
    outcomes = list(enumerate([0.7, 0.1, 0.1, 0.1]))
    a = ChanceSampling(3, seed=19)
    b = search.ChanceSampling(3, seed=19)
    assert a.sparse(2) and not a.should_sample(3)
    assert a.subsample(outcomes) == b.sample(outcomes) == [(0, 2 / 3), (1, 1 / 3)]
    assert a.subsample(outcomes) == b.sample(outcomes)


@pytest.mark.parametrize(
    "key,players,depth",
    [
        ("four_in_a_row", 2, 4),
        ("checkers", 2, 3),
        ("solitaire", 1, 3),
        ("solitaire_legacy", 1, 3),
        ("kingdomino", 2, 2),
        ("kingdomino", 3, 2),
        ("odin", 2, 2),
        ("odin", 3, 2),
        ("schotten_totten", 2, 2),
    ],
)
def test_exact_root_scores_order_and_restoration(key, players, depth):
    game = make_game(key, num_players=players, seed=19)
    state = game.initial_state()

    def snapshot():
        return (
            game.state_key(state),
            tuple(game.legal_actions(state)),
            tuple(game.observation_tensor(state, game.current_player(state))),
        )

    before = snapshot()

    def run(cache):
        result = alphabeta_root_scores(
            game, state, depth, use_transposition_table=cache, exact_root_scores=True
        )
        assert snapshot() == before
        assert result.action_scores
        assert all(score.bound == "exact" for score in result.action_scores.values())
        return result

    plain = run(False)
    cached = run(True)
    assert cached.chosen_action == plain.chosen_action
    assert cached.root_value == pytest.approx(plain.root_value, abs=1e-12)
    assert list(cached.action_scores) == list(plain.action_scores)
    for action, score in plain.action_scores.items():
        assert cached.action_scores[action].value == pytest.approx(score.value, abs=1e-12)


def test_teacher_can_retry_same_position_after_timeout():
    from rl.search_data import _targets_from_result

    game = make_game("four_in_a_row", seed=19)
    state = game.initial_state()
    before = game.state_key(state)
    mask = game.legal_actions_mask(state)
    expired = alphabeta_root_scores(game, state, 2, time_limit_sec=0)
    assert expired.metadata["timed_out"]
    assert _targets_from_result(game, state, expired, mask, None, 0.25) is None
    complete = alphabeta_root_scores(game, state, 2)
    assert _targets_from_result(game, state, complete, mask, None, 0.25) is not None
    assert game.state_key(state) == before
