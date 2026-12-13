"""Rules identity and all empty-column action sources agree."""

import json
from pathlib import Path

import pytest

from experiments.solitaire_diagnostics import restore_state, state_payload
from games.registry import make_game
from games.solitaire.cards import SUITS, Card
from games.solitaire.game import SolitaireGame, solitaire_rollout_priority_actions
from games.solitaire.state import SolitaireAction, SolitaireState, TableauCard
from interface.game_session import build_session
from rl.provenance import learning_schema, validate_learning_schema


@pytest.mark.parametrize("variant", ["classic_klondike", "legacy_any_rank"])
@pytest.mark.parametrize("rank", [7, 12, 13])
@pytest.mark.parametrize("suit", ["clubs", "hearts"])
@pytest.mark.parametrize("source", ["waste", "foundation", "single", "sequence"])
def test_empty_column_source_generation_apply_and_undo(variant, rank, suit, source):
    game = SolitaireGame(rules_variant=variant)
    state = SolitaireState(
        tableau=[[] for _ in range(7)],
        stock=[Card("spades", 2)],
        waste=[],
        foundations={s: [] for s in SUITS},
        rules_variant=variant,
    )
    card = Card(suit, rank)
    if source == "waste":
        state.waste = [card]
        action = SolitaireAction("WASTE_TO_TABLEAU", target_col=0)
    elif source == "foundation":
        state.foundations[suit] = [Card(suit, r) for r in range(1, rank + 1)]
        action = SolitaireAction(
            "FOUNDATION_TO_TABLEAU", source_col=SUITS.index(suit), target_col=0
        )
    else:
        state.tableau[1] = [TableauCard(card, True)]
        if source == "sequence":
            state.tableau[1].append(
                TableauCard(Card("diamonds" if suit == "clubs" else "spades", rank - 1), True)
            )
        action = SolitaireAction(
            "TABLEAU_TO_TABLEAU", source_col=1, target_col=0, count=len(state.tableau[1])
        )
    before = state_payload(state)
    allowed = variant == "legacy_any_rank" or rank == 13
    assert (action in game.legal_actions(state)) == allowed
    assert (action in game.legal_actions_rollout(state)) == allowed
    assert set(solitaire_rollout_priority_actions(state)) <= set(game.legal_actions(state))
    if allowed:
        token = game.apply_action(state, action)
        assert state.tableau[0][0].card == card
        assert game.clone_state(state).rules_variant == variant
        game.undo_action(state, token)
    else:
        with pytest.raises(ValueError, match="Illegal"):
            game.apply_action(state, action)
        with pytest.raises(ValueError, match="Illegal"):
            game.apply_action_no_undo(state, action)
    assert state_payload(state) == before


def test_registry_ui_and_learning_distinguish_identical_deals():
    classic = make_game("solitaire", seed=19)
    legacy = make_game("solitaire_legacy", seed=19)
    assert classic.initial_state().to_tuple() == legacy.initial_state().to_tuple()
    assert classic.rules_version == 2 and legacy.rules_version == 1
    assert classic.state_key(classic.initial_state()) != legacy.state_key(legacy.initial_state())
    for key, variant in [
        ("solitaire", "classic_klondike"),
        ("solitaire_legacy", "legacy_any_rank"),
    ]:
        session = build_session(key, ["human"], seed=19)
        assert session.render_payload()["rules_variant"] == variant
    with pytest.raises(ValueError, match="schema"):
        validate_learning_schema(learning_schema("solitaire_legacy"), "solitaire")


def test_replay_requires_unknown_rules_to_be_chosen_and_rejects_mismatch():
    state = SolitaireGame().initial_state()
    payload = state_payload(state)
    assert restore_state(payload).rules_variant == "classic_klondike"
    with pytest.raises(ValueError, match="mismatch"):
        restore_state(payload, rules_variant="legacy_any_rank")
    payload.pop("rules_variant")
    with pytest.raises(ValueError, match="Unknown"):
        restore_state(payload)
    assert (
        restore_state(payload, rules_variant="legacy_any_rank").rules_variant == "legacy_any_rank"
    )
    with pytest.raises(ValueError, match="Unknown"):
        SolitaireGame(rules_variant="invented")


def test_saved_legacy_winning_witness_decodes_and_finishes_legally():
    witness = json.loads(
        (Path(__file__).parent / "fixtures/solitaire_legacy_winning.json").read_text()
    )
    game = SolitaireGame(rules_variant=witness["rules_variant"])
    state = restore_state(witness["initial_state"])
    nonking_empty = 0
    for code in witness["actions"]:
        action = game.int_to_action(state, code)
        assert action is not None and game.action_to_int(state, action) == code
        if action.kind == "TABLEAU_TO_TABLEAU" and not state.tableau[action.target_col]:
            nonking_empty += state.tableau[action.source_col][-action.count].card.rank != 13
        game.apply_action(state, action)
    assert state.turn == witness["turns"] == 129
    assert nonking_empty == witness["nonking_empty_column_moves"] == 8
    assert game.terminal_reason(state) == "win" and game.rewards(state) == {0: 1.0}
