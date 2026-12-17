"""Regression coverage from tests/test_remediation_rules.py at 11ff0c4."""

import pytest

from games.checkers.game import CheckersGame
from games.checkers.state import P0_KING, P0_MAN, P1_KING, P1_MAN, CheckersState


def checkers_board(pieces):
    board = [[0] * 10 for _ in range(10)]
    for r, c, piece in pieces:
        board[r][c] = piece
    return CheckersState(board=board)


def test_captured_pieces_block_king_reversal():
    game = CheckersGame()
    state = checkers_board([(5, 4, P0_KING), (4, 3, P1_MAN), (6, 5, P1_MAN)])
    before = state.position_key()
    assert {len(a.captures) for a in game.legal_actions(state)} == {1}
    assert state.position_key() == before


def test_distinct_capture_routes_have_distinct_decodable_ids():
    game = CheckersGame()
    enemies = [(6, 5), (2, 7), (5, 0), (8, 3), (0, 3), (5, 8), (6, 3)]
    state = checkers_board([(3, 0, P0_KING)] + [(r, c, P1_MAN) for r, c in enemies])
    actions = game.legal_actions(state)
    routes = [a for a in actions if a.path[-1] == (1, 6)]
    assert len(routes) == 2
    assert routes[0].captures != routes[1].captures
    codes = [game.action_to_int(state, action) for action in actions]
    assert len(set(codes)) == len(actions)
    mask = game.legal_actions_mask(state)
    assert len(mask) == game.num_distinct_actions
    for action, code in zip(actions, codes, strict=True):
        assert mask[code] == 1
        assert game.int_to_action(state, code) == action
    assert game.int_to_action(state, -1) is None
    assert game.int_to_action(state, game.num_distinct_actions) is None


def test_man_movement_resets_only_the_non_progress_clock():
    game = CheckersGame()
    state = game.initial_state()
    state.non_progress_plies = 49
    game.apply_action(state, game.legal_actions(state)[0])
    assert state.non_progress_plies == 0
    assert not game.is_terminal(state)


def test_repetition_history_changes_reuse_key():
    game = CheckersGame()
    state = game.initial_state()
    future = state.copy()
    action = game.legal_actions(state)[0]
    game.apply_action(future, action)
    other = state.copy()
    other.repetition[future.position_key()] = 2
    assert game.state_key(state) != game.state_key(other)
    game.apply_action(other, action)
    assert game.is_terminal(other)


@pytest.mark.parametrize(
    "pieces,limit",
    [
        ([(9, 0, P0_KING), (0, 9, P1_KING)], 10),
        ([(9, 0, P0_KING), (0, 1, P1_KING), (0, 5, P1_KING), (0, 9, P1_KING)], 32),
    ],
)
def test_material_endgame_clock_is_copied_and_honored(pieces, limit):
    game = CheckersGame()
    state = checkers_board(pieces)
    assert state.endgame_deadline == limit
    assert state.copy().endgame_deadline == limit
    state.ply_count = limit
    assert game.is_terminal(state)
    assert game.rewards(state) == {0: 0.5, 1: 0.5}


def test_checkers_evaluation_does_not_depend_on_legal_cache():
    game = CheckersGame()
    state = checkers_board([(5, 4, P0_MAN), (4, 3, P1_MAN), (0, 1, P1_MAN)])
    value = game.heuristic_fast(state, 0)
    game.legal_actions(state)
    assert game.heuristic_fast(state, 0) == value
