"""Regression coverage from tests/test_packet_review_regressions.py at 11ff0c4."""

from games.kingdomino.game import KingdominoGame
from games.kingdomino.tiles import make_all_tiles


def test_kingdomino_partial_draws_with_different_next_rows_have_different_exact_keys():
    game = KingdominoGame(num_players=2, seed=0)
    first = game.initial_state()
    while not game.is_chance_node(first):
        game.apply_action(first, game.legal_actions(first)[0])
    second = first.copy()
    dealt = {t.tile_id for t in first.tile_stack} | {s.tile.tile_id for s in first.draft_slots}
    second.tile_stack[0] = next(tile for tile in make_all_tiles() if tile.tile_id not in dealt)
    for state in (first, second):
        game.apply_action(state, ("DRAW_TILE", state.tile_stack[0]))
    assert game.state_key(first) != game.state_key(second)
    for state in (first, second):
        while game.is_chance_node(state):
            game.apply_action(state, ("DRAW_TILE", state.tile_stack[0]))
    assert [s.tile for s in first.draft_slots] != [s.tile for s in second.draft_slots]
