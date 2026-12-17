"""Regression coverage from tests/test_remediation_rules.py at 11ff0c4."""

import random

import pytest

from games.kingdomino.game import KingdominoGame
from games.kingdomino.state import Phase as KingdomPhase


def test_kingdomino_observation_identifies_current_tile_and_off_center_cells():
    from games.kingdomino.board import PlacedHalf
    from games.kingdomino.tiles import make_all_tiles

    game = KingdominoGame(num_players=2, seed=8)
    tiles = {tile.tile_id: tile for tile in make_all_tiles()}
    state = game.initial_state()
    state.phase = KingdomPhase.PLACEMENT
    state.placement_idx = 0
    state.placement_queue = [(0, tiles[8])]
    other = state.copy()
    other.placement_queue = [(0, tiles[29])]
    assert game.observation_tensor(state, 0) != game.observation_tensor(other, 0)
    common = next(
        action for action in game.legal_actions(state) if action in game.legal_actions(other)
    )
    game.apply_action(state, common)
    game.apply_action(other, common)
    assert game.observation_tensor(state, 0) != game.observation_tensor(other, 0)
    before = game.observation_tensor(state, 0)
    state.players[0].board.grid[(4, 0)] = PlacedHalf(tiles[8].left, 8)
    assert game.observation_tensor(state, 0) != before


@pytest.mark.parametrize("players", [2, 3, 4])
def test_kingdomino_place_then_select_and_all_phase_undos(players):
    game = KingdominoGame(num_players=players, seed=3)
    state = game.initial_state()
    rng = random.Random(3)
    saw_place_select = False
    for _ in range(300):
        if game.is_terminal(state):
            break
        phase = state.phase
        actor = game.current_player(state)
        action = (
            game.sample_chance_action(state, rng)
            if game.is_chance_node(state)
            else rng.choice(game.legal_actions(state))
        )
        before = game.state_key(state)
        token = game.apply_action(state, action)
        after = game.state_key(state)
        if phase == KingdomPhase.PLACEMENT and state.phase == KingdomPhase.DRAFT:
            saw_place_select = True
            assert game.current_player(state) == actor
            assert any(slot.available for slot in state.draft_slots)
        game.undo_action(state, token)
        assert game.state_key(state) == before
        game.apply_action(state, action)
        assert game.state_key(state) == after
    assert game.is_terminal(state)
    assert saw_place_select
