from __future__ import annotations

from games.solitaire.cards import Card
from games.solitaire.game import (
    SolitaireGame,
)
from games.solitaire.state import (
    TableauCard,
)
from tests.support.solitaire import _empty_state


def test_solitaire_position_keys_match_individual_key_methods():
    state = SolitaireGame(seed=8).initial_state()
    state.invalidate_key_caches()

    exact_key, public_key = state.position_keys()

    assert exact_key == state.position_key()
    assert public_key == state.public_position_key()
    assert state._position_key_cache == exact_key
    assert state._public_position_key_cache == public_key


def test_canonical_public_key_reduces_only_tableau_column_symmetry():
    state = _empty_state()
    state.stock = [Card("clubs", 7)]
    state.tableau[0] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("spades", 4), True),
    ]
    state.tableau[1] = [TableauCard(Card("hearts", 5), True)]
    public_key = state.public_position_key()
    canonical_key = state.canonical_public_position_key()

    state.tableau[0], state.tableau[1] = state.tableau[1], state.tableau[0]
    state.invalidate_key_caches()

    assert state.public_position_key() != public_key
    assert state.canonical_public_position_key() == canonical_key

    state.foundations["clubs"].append(Card("clubs", 1))
    state.invalidate_key_caches()
    assert state.canonical_public_position_key() != canonical_key


def test_canonical_public_key_cache_is_restored_by_undo():
    game = SolitaireGame(seed=8)
    state = game.initial_state()
    before = state.canonical_public_position_key()
    action = game.legal_actions(state)[0]

    undo = game.apply_action(state, action)
    assert state.canonical_public_position_key() != before
    game.undo_action(state, undo)

    assert state.canonical_public_position_key() == before


def test_solitaire_state_key_includes_repeat_history():
    game = SolitaireGame(seed=2)
    state = game.initial_state()
    clone = state.copy()

    clone.seen_public_positions[clone.public_position_key()] = 4

    assert game.state_key(clone) != game.state_key(state)


def test_solitaire_cached_keys_restore_after_apply_undo():
    game = SolitaireGame(seed=8)
    state = game.initial_state()
    before = game.state_key(state)
    action = game.legal_actions(state)[0]

    token = game.apply_action(state, action)
    assert game.state_key(state) != before

    game.undo_action(state, token)
    assert game.state_key(state) == before


def test_solitaire_no_undo_apply_matches_normal_transition():
    game = SolitaireGame(seed=8)
    state_a = game.initial_state()
    state_b = game.initial_state()
    action = game.legal_actions(state_a)[0]

    game.apply_action(state_a, action)
    game.apply_action_no_undo(state_b, action)

    assert state_b.to_tuple() == state_a.to_tuple()
    assert state_b.seen_positions == state_a.seen_positions
    assert state_b.seen_public_positions == state_a.seen_public_positions
