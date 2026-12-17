import random

from games.four_in_a_row.game import FourInARowGame


def _play(state, moves):
    for col in moves:
        state.apply_move(col)


def _policy_action(game, state, seed=1):
    policy = game.default_rollout_policy()
    assert policy is not None
    return policy(game, state, random.Random(seed))


def test_rollout_policy_takes_immediate_win():
    game = FourInARowGame()
    state = game.initial_state()
    _play(state, [0, 6, 1, 6, 2, 5])

    assert _policy_action(game, state) == 3


def test_rollout_policy_blocks_single_immediate_opponent_win():
    game = FourInARowGame()
    state = game.initial_state()
    _play(state, [6, 0, 6, 1, 5, 2])

    assert _policy_action(game, state) == 3


def test_rollout_policy_avoids_giving_immediate_reply_win():
    game = FourInARowGame()
    state = game.initial_state()
    state.grid[5][0] = 2
    state.grid[5][1] = 1
    state.grid[4][1] = 2
    state.grid[5][2] = 1
    state.grid[4][2] = 1
    state.grid[3][2] = 2
    state.grid[5][3] = 2
    state.grid[4][3] = 1
    state.current = 0

    action = _policy_action(game, state)

    assert action != 3
    assert action in game.legal_actions_rollout(state)


def test_rollout_policy_prefers_center_on_quiet_board():
    game = FourInARowGame()
    state = game.initial_state()

    assert _policy_action(game, state) == 3
