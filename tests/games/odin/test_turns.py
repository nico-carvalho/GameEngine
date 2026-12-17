"""Regression coverage from tests/test_remediation_rules.py at 11ff0c4."""

from games.odin.game import OdinGame
from games.odin.state import Phase as OdinPhase


def test_odin_nonleader_uniform_hand_does_not_end_hand():
    state = OdinGame(seed=1).initial_state()
    state.current_player = 1
    state.hands = [[(1, 0), (2, 0)], [(3, 0), (4, 1)]]
    state.point_limit = 1
    state._check_trick_start_win()
    assert state.phase != OdinPhase.GAME_OVER
    assert state.round_winner is None


def test_odin_hand_starter_rotates_independently_of_winner():
    state = OdinGame(num_players=3, seed=1).initial_state()
    state.hand_starter = 0
    state.current_player = 2
    state._start_dealing()
    assert state.hand_starter == state.current_player == 1
    assert state.copy().hand_starter == 1


def test_odin_keep_undo_restores_actor():
    game = OdinGame(seed=1)
    state = game.initial_state()
    state.phase = OdinPhase.KEEP
    state.current_player = 0
    state.hands = [[(3, 0), (4, 1)], [(5, 0), (6, 1)]]
    state.pending_old_cards = [(1, 0), (2, 0)]
    before = state._snapshot()
    token = game.apply_action(state, game.legal_actions(state)[0])
    game.undo_action(state, token)
    assert state._snapshot() == before
