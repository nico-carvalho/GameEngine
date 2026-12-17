"""Regression coverage from tests/test_packet_review_regressions.py at 11ff0c4."""

import random

import pytest

from games.odin.cards import make_deck
from games.odin.game import OdinGame


def test_odin_rejects_illegal_opening_win_before_mutation():
    game = OdinGame(seed=0, point_limit=1)
    state = game.initial_state()
    hand = tuple(state.hands[state.current_player])
    for move in [("PLAY", hand), ("PLAY", (hand[0], hand[0])), ("PASS",), ("KEEP", hand[0])]:
        before = state._snapshot()
        assert move not in game.legal_actions(state)
        with pytest.raises(ValueError, match="Illegal Odin"):
            game.apply_action(state, move)
        assert before == state._snapshot()
        assert not game.is_terminal(state)


def test_odin_particle_keys_distinguish_public_trick_discards():
    game = OdinGame(seed=0)
    first = game.initial_state()
    pid = first.current_player
    second = first.copy()
    played = first.hands[pid][0]
    alternative = next(card for card in make_deck() if all(card not in h for h in first.hands))
    second.hands[pid].remove(played)
    second.hands[pid].append(alternative)
    for state, card in [(first, played), (second, alternative)]:
        game.apply_action(state, ("PLAY", (card,)))
        game.apply_action(state, ("PASS",))
    assert alternative in game.sample_determinization(first, pid, random.Random(0)).hands[1 - pid]
    assert game.information_state_key(first, pid) != game.information_state_key(second, pid)
