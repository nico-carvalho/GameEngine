"""Regression coverage from tests/test_remediation_rules.py at 11ff0c4."""

from games.schotten_totten.cards import COLORS, ClanCard
from games.schotten_totten.game import SchottenTottenGame


def test_schotten_completion_order_survives_clone_and_undo():
    game = SchottenTottenGame(seed=1)
    state = game.initial_state()
    frontier = state.frontiers[0]
    for pid, color in ((0, "red"), (1, "blue")):
        for value in (7, 8):
            frontier.sides[pid].add_card(ClanCard(value, color))
    state.current_player_id = 1
    state.hands = [[ClanCard(9, "red")], [ClanCard(9, "blue")]]
    occupied = {ClanCard(value, color) for value in (7, 8, 9) for color in ("red", "blue")}
    remaining = [
        ClanCard(value, color)
        for color in COLORS
        for value in range(1, 10)
        if ClanCard(value, color) not in occupied
    ]
    for hand in state.hands:
        hand.extend(remaining.pop() for _ in range(5))
    state.deck.cards = remaining
    first = state.apply_move(("PLAY", 0, 0))
    passed = state.apply_move(("PASS_CLAIM",))
    drawn = state.apply_move(("DRAW", state.deck.cards[0]))
    assert state.current_player_id == 0
    second = state.apply_move(("PLAY", 0, 0))
    assert frontier.winner() == 1
    assert state.copy().frontiers[0].winner() == 1
    state.undo_move(second)
    assert frontier.first_completed == 1
    state.undo_move(drawn)
    state.undo_move(passed)
    state.undo_move(first)
    assert frontier.first_completed is None


def test_schotten_claim_pool_does_not_use_own_hand():
    state = SchottenTottenGame(seed=1).initial_state()
    public_pool = state.claim_unrevealed_mask()
    state.hands[0] = [ClanCard(9, "B")]
    assert state.claim_unrevealed_mask() == public_pool
