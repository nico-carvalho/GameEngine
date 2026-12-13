"""Minimal legal action witnesses from the reviewed progression failures."""

import json
import random
from pathlib import Path

import pytest

from games.schotten_totten.cards import ClanCard
from games.schotten_totten.game import SchottenTottenGame


def signature(state):
    return (
        tuple(tuple(hand) for hand in state.hands),
        tuple(state.deck.cards),
        tuple(
            (tuple(f.sides[0].cards), tuple(f.sides[1].cards), f.claimed_by, f.first_completed)
            for f in state.frontiers
        ),
        state.current_player_id,
        state.turn,
        state.winner,
        state._claim_pending,
        state._draw_pending,
        state._draw_player,
        state._draw_owed,
    )


def replay(name):
    case = json.loads((Path(__file__).parent / "fixtures/schotten_progression.json").read_text())[
        name
    ]
    game = SchottenTottenGame(seed=case["seed"])
    state = game.initial_state()
    for raw in case["trace"]:
        action = ("DRAW", ClanCard(*raw[1])) if raw[0] == "DRAW" else tuple(raw)
        legal = (
            [a for a, _ in game.chance_outcomes(state)]
            if game.is_chance_node(state)
            else game.legal_actions(state)
        )
        assert action in legal
        before = signature(state)
        token = game.apply_action(state, action)
        after = signature(state)
        game.undo_action(state, token)
        assert signature(state) == before
        game.apply_action(state, action)
        assert signature(state) == after
    return game, state


def test_nonempty_deck_skips_stranded_player():
    game, state = replay("dead")
    assert len(state.deck) == 11
    assert state.current_player_id == 0
    assert game.legal_actions(state)
    assert not game.is_terminal(state)


def test_claim_only_turn_does_not_draw_a_seventh_card():
    game, state = replay("hand")
    assert state.current_player_id == 1 and len(state.hands[1]) == 6
    assert ("PASS_CLAIM",) in game.legal_actions(state)
    before = signature(state)
    token = game.apply_action(state, ("PASS_CLAIM",))
    assert not game.is_chance_node(state)
    assert len(state.hands[1]) == 6
    assert game.legal_actions(state) or game.is_terminal(state)
    game.undo_action(state, token)
    assert signature(state) == before


@pytest.mark.parametrize("seed", range(20))
def test_public_progression_conserves_cards_and_terminal_is_absorbing(seed):
    game = SchottenTottenGame(seed=seed)
    state = game.initial_state()
    rng = random.Random(seed)
    last = None
    for _ in range(500):
        if game.is_terminal(state):
            break
        cards = (
            state.deck.cards
            + state.hands[0]
            + state.hands[1]
            + [card for f in state.frontiers for side in f.sides for card in side.cards]
        )
        assert len(cards) == len(set(cards)) == 54
        assert max(map(len, state.hands)) <= 6
        legal = (
            [a for a, _ in game.chance_outcomes(state)]
            if game.is_chance_node(state)
            else game.legal_actions(state)
        )
        assert legal
        last = rng.choice(legal)
        before = signature(state)
        token = game.apply_action(state, last)
        after = signature(state)
        assert signature(game.clone_state(state)) == after
        game.undo_action(state, token)
        assert signature(state) == before
        game.apply_action(state, last)
    assert game.is_terminal(state)
    before, rewards = signature(state), game.rewards(state)
    assert game.legal_actions(state) == game.legal_actions_rollout(state) == []
    assert game.chance_outcomes(state) == []
    for action in (last, ("PASS_CLAIM",), ("PLAY", 0, 0)):
        with pytest.raises(ValueError, match="over"):
            game.apply_action(state, action)
        assert signature(state) == before and game.rewards(state) == rewards


def test_both_blocked_draws_without_spinning_even_with_deck():
    game = SchottenTottenGame(seed=0)
    state = game.initial_state()
    state.hands = [[], []]
    state._check_winner()
    assert state.winner == -1
    assert game.legal_actions(state) == []


def test_illegal_opening_claims_and_bad_plays_are_atomic():
    game = SchottenTottenGame(seed=1)
    state = game.initial_state()
    before = signature(state)
    for action in [
        ("CLAIM", 0),
        ("CLAIM", 1),
        ("CLAIM", 2),
        ("PLAY", 0, 99),
        ("PLAY", -1, 0),
        ("PASS_CLAIM",),
        ("DRAW", state.deck.cards[0]),
    ]:
        with pytest.raises(ValueError, match="Illegal"):
            game.apply_action(state, action)
        assert signature(state) == before
    game.apply_action(state, ("PLAY", 0, 0))
    before = signature(state)
    with pytest.raises(ValueError):
        game.apply_action(state, ("PLAY", 0, 0))
    assert signature(state) == before
