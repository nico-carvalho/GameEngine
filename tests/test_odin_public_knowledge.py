import random
from unittest.mock import patch

import pytest

from games.odin.game import OdinGame
from games.odin.state import Phase


@pytest.mark.parametrize("players", range(2, 7))
def test_random_initial_leader_covers_every_seat_and_rotates_later(players):
    for seat in range(players):
        with patch.object(random.Random, "randrange", return_value=seat):
            state = OdinGame(num_players=players, seed=19).initial_state()
        assert state.hand_starter == state.current_player == seat
        state._start_dealing()
        assert state.hand_starter == state.current_player == (seat + 1) % players
    a = OdinGame(num_players=players, seed=19).initial_state()
    b = OdinGame(num_players=players, seed=19).initial_state()
    assert a.hands == b.hands and a.current_player == b.current_player


def pickup_state():
    game = OdinGame(seed=6)
    state = game.initial_state()
    opener = state.current_player
    action = next(a for a in game.legal_actions(state) if a[0] == "PLAY")
    forced = action[1][0]
    game.apply_action(state, action)
    holder = state.current_player
    reply = next(a for a in game.legal_actions(state) if a[0] == "PLAY")
    game.apply_action(state, reply)
    return game, state, opener, holder, forced


def test_forced_public_pickup_is_preserved_in_every_world_and_removed_when_played():
    game, state, viewer, holder, forced = pickup_state()
    assert forced in state.known_hands[holder]
    before = game.information_state_key(state, viewer)
    for seed in range(40):
        world = game.sample_determinization(state, viewer, random.Random(seed))
        assert forced in world.hands[holder]
        assert game.information_state_key(world, viewer) == before
    state.discard_pile.extend(state.table)
    state.table = []
    state.table_value = 0
    state.current_player = holder
    before = game.observation(state, viewer)
    token = game.apply_action(state, ("PLAY", (forced,)))
    assert forced not in state.known_hands[holder]
    game.undo_action(state, token)
    assert game.observation(state, viewer) == before
    state._start_dealing()
    assert all(not known for known in state.known_hands)


def test_known_hand_is_part_of_public_key_but_unrelated_hidden_allocations_are_not():
    game, state, viewer, holder, forced = pickup_state()
    known_key = game.information_state_key(state, viewer)
    other = state.copy()
    other.known_hands[holder].clear()
    assert game.information_state_key(other, viewer) != known_key
    other = game.sample_determinization(state, viewer, random.Random(777))
    assert game.information_state_key(other, viewer) == known_key
    assert forced in other.known_hands[holder]


def test_visible_keep_choice_adds_known_holder_and_undo_restores_it():
    game = OdinGame(seed=6)
    state = game.initial_state()
    holder = state.current_player
    state.pending_old_cards = [(1, 0), (2, 0)]
    state.hands[holder] = [c for c in state.hands[holder] if c not in state.pending_old_cards]
    state.phase = Phase.KEEP
    token = game.apply_action(state, ("KEEP", (1, 0)))
    assert (1, 0) in state.known_hands[holder]
    assert (2, 0) in state.discard_pile
    game.undo_action(state, token)
    assert not state.known_hands[holder]
