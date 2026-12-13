from __future__ import annotations

import json

import pytest

from engine.game import GameType
from games.checkers.game import CheckersGame
from games.checkers.state import (
    EMPTY,
    P0_KING,
    P0_MAN,
    P1_KING,
    P1_MAN,
    CheckersAction,
    CheckersState,
)
from games.registry import make_game
from interface.adapters.checkers_view import CheckersView


def empty_state(current: int = 0) -> CheckersState:
    state = CheckersState(board=[[EMPTY] * 10 for _ in range(10)], current=current)
    state.repetition[state.position_key()] = 1
    return state


def test_metadata_initial_position_and_registry():
    game = make_game("checkers")
    state = game.initial_state()
    assert isinstance(game, CheckersGame)
    assert game.game_type & GameType.PERFECT_INFORMATION
    assert sum(piece == P0_MAN for row in state.board for piece in row) == 20
    assert sum(piece == P1_MAN for row in state.board for piece in row) == 20
    assert len(game.legal_actions(state)) == 9


def test_quiet_move_apply_undo_is_exact():
    game = CheckersGame()
    state = game.initial_state()
    before = state.copy()
    action = game.legal_actions(state)[0]
    token = game.apply_action(state, action)
    assert state.current == 1
    game.undo_action(state, token)
    assert state == before


def test_capture_is_mandatory_and_men_capture_backwards():
    game = CheckersGame()
    state = empty_state()
    state.board[4][3] = P0_MAN
    state.board[5][4] = P1_MAN
    state.board[6][1] = P0_MAN  # this piece has quiet moves only
    actions = game.legal_actions(state)
    assert actions == [CheckersAction(((4, 3), (6, 5)), ((5, 4),))]


def test_only_maximum_capture_sequences_are_legal():
    game = CheckersGame()
    state = empty_state()
    state.board[6][1] = P0_MAN
    state.board[5][2] = P1_MAN
    state.board[3][4] = P1_MAN
    state.board[6][7] = P0_MAN
    state.board[5][8] = P1_MAN
    actions = game.legal_actions(state)
    assert len(actions) == 1
    assert actions[0].captures == ((5, 2), (3, 4))
    assert actions[0].path == ((6, 1), (4, 3), (2, 5))


def test_flying_king_has_long_moves_and_multiple_landing_captures():
    game = CheckersGame()
    state = empty_state()
    state.board[7][0] = P0_KING
    quiet = game.legal_actions(state)
    assert CheckersAction(((7, 0), (2, 5))) in quiet
    state = empty_state()
    state.board[7][0] = P0_KING
    state.board[4][3] = P1_MAN
    captures = game.legal_actions(state)
    assert all(action.captures == ((4, 3),) for action in captures)
    assert {a.path[-1] for a in captures} == {(3, 4), (2, 5), (1, 6), (0, 7)}


def test_promotion_terminal_rewards_and_draw():
    game = CheckersGame()
    state = empty_state()
    state.board[1][2] = P0_MAN
    state.board[9][8] = P1_MAN
    action = CheckersAction(((1, 2), (0, 1)))
    game.apply_action(state, action)
    assert state.board[0][1] == P0_KING

    won = empty_state(current=1)
    won.board[0][1] = P0_KING
    assert game.is_terminal(won)
    assert game.rewards(won) == {0: 1.0, 1: 0.0}

    draw = empty_state()
    draw.board[9][0] = P0_KING
    draw.board[0][1] = P1_KING
    draw.non_progress_plies = game.DRAW_NON_PROGRESS_PLIES
    assert game.rewards(draw) == {0: 0.5, 1: 0.5}


def test_observation_encoding_heuristic_and_action_encoding():
    game = CheckersGame()
    state = game.initial_state()
    action = game.legal_actions(state)[0]
    slot = game.action_to_int(state, action)
    assert 0 <= slot < game.num_distinct_actions
    assert game.int_to_action(state, slot) == action
    assert len(game.observation_tensor(state, 0)) == 504
    assert -1.0 <= game.heuristic(state, 0) <= 1.0
    json.dumps(game.observation(state, 0))


def test_view_adapter_round_trip_and_json_payload():
    game = CheckersGame()
    state = game.initial_state()
    view = CheckersView()
    payload = view.render_data(game, state, 0)
    legal = view.legal_actions_payload(game, state)
    decoded = view.encode_action(state, legal[0]["raw"])
    assert decoded in game.legal_actions(state)
    assert payload["type"] == "checkers"
    json.dumps(payload)
    json.dumps(legal)


def test_illegal_move_rejected_and_threefold_draw():
    game = CheckersGame()
    state = game.initial_state()
    with pytest.raises(ValueError):
        game.apply_action(state, CheckersAction(((6, 1), (4, 3))))
    state.repetition[state.position_key()] = 3
    state.current_repetition_count = 3
    assert game.is_terminal(state)


def test_legal_cache_survives_search_and_alternative_undo_branches():
    from algorithms.minimax.search import alphabeta_root_scores

    game = CheckersGame()
    state = game.initial_state()
    original = state.copy()
    held = game.legal_actions(state)
    expected = list(held)
    assert game.legal_actions(state) == held
    assert game.legal_actions(state) is not held
    result = alphabeta_root_scores(game, state, depth=3, use_transposition_table=True)
    assert result.chosen_action in expected
    assert held == expected
    assert state == original
    for action in expected[:2]:
        token = game.apply_action(state, action)
        child_actions = list(game.legal_actions(state))
        state._legal_cache_key = None
        state._legal_cache = None
        assert game.legal_actions(state) == child_actions
        game.undo_action(state, token)
        assert game.legal_actions(state) == held
        assert state == original
        assert held == expected


def test_cache_layout_side_and_history_are_state_local():
    game = CheckersGame()
    original = game.initial_state()
    actions = list(game.legal_actions(original))
    other_side = game.initial_state()
    other_side.current = 1
    assert game.legal_actions(other_side) != actions
    repeat = game.initial_state()
    repeat.current_repetition_count = 3
    repeat.repetition[repeat.position_key()] = 3
    assert game.is_terminal(repeat)
    assert game.legal_actions(repeat) == []
    clock = game.initial_state()
    clock.non_progress_plies = game.DRAW_NON_PROGRESS_PLIES
    assert game.is_terminal(clock)
    assert game.legal_actions(clock) == []
    assert game.legal_actions(original) == actions
