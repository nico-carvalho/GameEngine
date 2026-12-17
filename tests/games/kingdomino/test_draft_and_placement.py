import itertools
import random
from collections import Counter
from unittest.mock import patch

import pytest

from games.kingdomino.game import KingdominoGame
from games.kingdomino.state import Phase
from games.kingdomino.tiles import Terrain, make_all_tiles
from interface.game_session import build_session


def test_numbered_dominoes_and_independent_terrain_inventory():
    tiles = make_all_tiles()
    assert [t.tile_id for t in tiles] == list(range(1, 49))
    assert [
        (t.left.terrain, t.right.terrain, t.left.crowns, t.right.crowns) for t in tiles[19:21]
    ] == [(Terrain.WHEAT, Terrain.WATER, 1, 0), (Terrain.WHEAT, Terrain.GRASS, 1, 0)]
    assert Counter(h.terrain for t in tiles for h in (t.left, t.right)) == {
        Terrain.WHEAT: 26,
        Terrain.WATER: 18,
        Terrain.FOREST: 22,
        Terrain.GRASS: 14,
        Terrain.SWAMP: 10,
        Terrain.MINE: 6,
    }


def test_all_labeled_king_permutations_produce_six_owner_orders():
    orders = Counter()
    for permutation in itertools.permutations(range(4)):

        def shuffle(_rng, values, permutation=permutation):
            if len(values) == 4:
                labeled = values[:]
                values[:] = [labeled[index] for index in permutation]

        with patch.object(random.Random, "shuffle", shuffle):
            state = KingdominoGame(num_players=2, seed=0).initial_state()
        expected = tuple(label // 2 for label in permutation)
        assert tuple(state.pick_order) == expected
        orders[expected] += 1
    assert len(orders) == 6 and set(orders.values()) == {4}


@pytest.mark.parametrize("players,size,total", [(2, 5, 24), (3, 5, 36), (4, 5, 48), (2, 7, 48)])
def test_supported_decks_finish_with_every_tile_accounted_for(players, size, total):
    game = KingdominoGame(num_players=players, board_size=size, seed=0)
    state = game.initial_state()
    assert len(state.tile_stack) + len(state.draft_slots) == total
    choices = Counter()
    rng = random.Random(19)
    for _ in range(300):
        if game.is_terminal(state):
            break
        if game.is_chance_node(state):
            action = game.sample_chance_action(state, rng)
        else:
            action = game.legal_actions(state)[0]
            if action[0] == "SELECT":
                choices[state.current_player_id()] += 1
        game.apply_action(state, action)
    assert game.is_terminal(state)
    assert sum(choices.values()) == total
    if size == 7:
        assert choices == {0: 24, 1: 24}
    seen = []
    for p in state.players:
        seen.extend({cell.tile_id for cell in p.board.grid.values() if cell.tile_id})
        seen.extend(p.board.discarded_tiles)
        assert len(p.board.grid) <= size * size
    assert len(seen) == len(set(seen)) == total
    if size == 7:
        session = build_session(
            "kingdomino", ["human", "human"], seed=0, game_options={"board_size": 7}
        )
        assert len(session.state.tile_stack) + len(session.state.draft_slots) == 48


def test_public_discards_never_return_to_worlds_or_share_particle_keys():
    game = KingdominoGame(num_players=4, seed=0)
    state = game.initial_state()
    discarded = state.tile_stack.pop()
    state.players[0].board.discarded_tiles.append(discarded.tile_id)
    other = state.copy()
    other.players[0].board.discarded_tiles = [state.tile_stack[0].tile_id]
    assert game.information_state_key(state, 0) != game.information_state_key(other, 0)
    for seed in range(40):
        world = game.sample_determinization(state, 0, random.Random(seed))
        ids = [t.tile_id for t in world.tile_stack]
        assert discarded.tile_id not in ids and len(ids) == len(set(ids)) == len(state.tile_stack)


def test_direct_place_validation_agrees_with_generator_without_enumerating(monkeypatch):
    game = KingdominoGame(seed=0)
    state = game.initial_state()
    state.phase = Phase.PLACEMENT
    state.placement_queue = [(0, state.draft_slots[0].tile)]
    legal = set(game.legal_actions(state))
    board = state.players[0].board
    before = game.state_key(state)
    monkeypatch.setattr(
        board, "valid_placements", lambda *_: pytest.fail("re-enumerated placements")
    )
    for action in legal:
        token = game.apply_action(state, action)
        game.undo_action(state, token)
        assert game.state_key(state) == before
    for action in [
        ("PLACE", 0, 0, 0),
        ("PLACE", 1, 0, 4),
        ("PLACE", 1.5, 0, 0),
        ("PLACE", 1),
        ("DISCARD",),
    ]:
        with pytest.raises(ValueError):
            game.apply_action(state, action)
        assert game.state_key(state) == before


def test_opening_king_order_is_public_in_every_view():
    from interface.adapters.kingdomino_view import KingdominoView

    tensors = []
    for seed, order in [(158, [1, 0, 0, 1]), (2408, [1, 1, 0, 0])]:
        game = KingdominoGame(num_players=2, seed=seed)
        state = game.initial_state()
        assert game.observation(state, 1)["pick_order"] == order
        assert str(order) in game.observation_string(state, 1)
        assert KingdominoView().render_data(game, state, 1)["pick_order"] == order
        tensors.append(game.observation_tensor(state, 1))
    assert tensors[0] != tensors[1]


def test_draw_rejects_missing_tile_and_undo_restores_exact_slot():
    game = KingdominoGame(seed=0)
    state = game.initial_state()
    while not game.is_chance_node(state):
        game.apply_action(state, game.legal_actions(state)[0])

    class DrawStack(list):
        def __contains__(self, value):
            pytest.fail("draw validation rescanned the stack for membership")

        def remove(self, value):
            pytest.fail("draw removal rescanned the stack")

    state.tile_stack = DrawStack(state.tile_stack)
    before = list(state.tile_stack)
    with pytest.raises(ValueError, match="Illegal Kingdomino move"):
        game.apply_action(state, ("DRAW_TILE", None))
    assert state.tile_stack == before
    token = game.apply_action(state, ("DRAW_TILE", before[-1]))
    game.undo_action(state, token)
    assert state.tile_stack == before
