"""Direct validation, codec and optimized mutation agree on both rule sets."""

from random import Random

import pytest

from games.registry import make_game
from games.solitaire.state import SolitaireAction


@pytest.mark.parametrize("key", ["solitaire", "solitaire_legacy"])
def test_direct_validation_matches_generated_moves_and_undo(key):
    g = make_game(key, seed=19)
    s = g.initial_state()
    rng = Random(61)
    candidates = [
        SolitaireAction(kind) for kind in ("DRAW_STOCK", "RESET_STOCK", "WASTE_TO_FOUNDATION")
    ]
    for col in range(7):
        candidates.extend(
            [
                SolitaireAction("TABLEAU_TO_FOUNDATION", source_col=col),
                SolitaireAction("WASTE_TO_TABLEAU", target_col=col),
            ]
        )
        candidates.extend(
            SolitaireAction("FOUNDATION_TO_TABLEAU", source_col=i, target_col=col) for i in range(4)
        )
        candidates.extend(
            SolitaireAction("TABLEAU_TO_TABLEAU", source_col=i, target_col=col, count=n)
            for i in range(7)
            for n in range(1, 14)
        )
    for _ in range(48):
        before = g.state_key(s)
        legal = g.legal_actions(s)
        assert set(legal) == {a for a in candidates if g._is_legal_action(s, a)}
        mask = g.legal_actions_mask(s)
        assert sum(mask) == len(legal)
        for action in legal:
            slot = g.action_to_int(s, action)
            assert mask[slot] and g.int_to_action(s, slot) == action
        if not legal:
            break
        chosen = rng.choice(legal)
        copy = g.clone_state(s)
        g.apply_action_no_undo(copy, chosen)
        undo = g.apply_action(s, chosen)
        assert g.state_key(s) == g.state_key(copy)
        g.undo_action(s, undo)
        assert g.state_key(s) == before
        s = copy
