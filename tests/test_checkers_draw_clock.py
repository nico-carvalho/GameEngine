import json
from pathlib import Path

import pytest

from games.checkers.game import CheckersGame
from games.checkers.state import P0_KING, P1_KING, CheckersAction, CheckersState


def position(lone=(7, 2), others=((6, 5), (5, 2), (0, 5)), swap=False):
    board = [[0] * 10 for _ in range(10)]
    board[lone[0]][lone[1]] = P1_KING if swap else P0_KING
    for r, c in others:
        board[r][c] = P0_KING if swap else P1_KING
    return CheckersState(board, current=0 if swap else 1)


@pytest.mark.parametrize("swap", [False, True])
def test_five_moves_per_side_long_diagonal_witness_and_undo(swap):
    game = CheckersGame()
    state = position(swap=swap)
    assert state.endgame_deadline == 10
    trace = json.loads((Path(__file__).parent / "fixtures/checkers_diagonal.json").read_text())[
        "moves"
    ]
    for path in trace:
        before = state.copy()
        action = CheckersAction(tuple(tuple(p) for p in path))
        token = game.apply_action(state, action)
        after = state.copy()
        game.undo_action(state, token)
        assert state == before
        game.apply_action(state, action)
        assert state == after
    assert state.ply_count == 10 and game.is_terminal(state)
    assert game.legal_actions(state) == []
    assert game.rewards(state) == {0: 0.5, 1: 0.5}


def test_entering_leaving_and_sharing_diagonal_never_extend_active_deadline():
    off = position(lone=(7, 0))
    assert off.endgame_deadline == 32
    off.board[7][0] = 0
    off.board[7][2] = P0_KING
    off.ply_count = 4
    off.update_endgame_deadline()
    assert off.endgame_deadline == 14
    off.board[7][2] = 0
    off.board[7][0] = P0_KING
    off.update_endgame_deadline()
    assert off.endgame_deadline == 14
    shared = position(others=((8, 1), (5, 2), (0, 5)))
    assert shared.endgame_deadline == 32


@pytest.mark.parametrize("ply", [2, 9])
def test_capture_win_precedes_clock_draw(ply):
    game = CheckersGame()
    state = position(lone=(5, 4), others=((4, 3),))
    state.current = 0
    state.ply_count = ply
    state.endgame_deadline = 10
    action = next(a for a in game.legal_actions(state) if a.captures)
    game.apply_action(state, action)
    assert game.is_terminal(state)
    assert game.rewards(state) == {0: 1.0, 1: 0.0}


def test_public_action_lists_do_not_mutate_shared_cached_successors():
    game = CheckersGame()
    state = game.initial_state()
    expected = game.legal_actions(state)
    sibling = game.clone_state(state)
    assert isinstance(state._legal_cache, tuple)
    returned = game.legal_actions(sibling)
    returned.pop()
    returned.sort(key=repr, reverse=True)
    returned.clear()
    assert game.legal_actions(state) == game.legal_actions(sibling) == expected
    for action in expected:
        token = game.apply_action(state, action)
        game.undo_action(state, token)
        assert game.legal_actions(state) == expected


def test_draw_history_is_search_identity_but_not_repetition_position():
    game = CheckersGame()
    state = position()
    other = state.copy()
    other.ply_count = 4
    assert state.position_key() == other.position_key()
    assert game.state_key(state) != game.state_key(other)
