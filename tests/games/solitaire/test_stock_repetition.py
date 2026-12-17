"""Regression coverage from tests/test_packet_review_regressions.py at 11ff0c4."""

import random

from games.solitaire.game import SolitaireGame


def test_solitaire_sampled_world_keeps_known_stock_cycle_repetition():
    game = SolitaireGame(seed=19)
    state = game.initial_state()
    while not game.is_terminal(state):
        move = next(a for a in game.legal_actions(state) if a.kind in {"RESET_STOCK", "DRAW_STOCK"})
        sampled = game.sample_determinization(state, 0, random.Random(7))
        game.apply_action(state, move)
        game.apply_action(sampled, move)
        assert game.terminal_reason(sampled) == game.terminal_reason(state)
    assert state.turn == 90 and game.terminal_reason(state) == "repeated_position"
