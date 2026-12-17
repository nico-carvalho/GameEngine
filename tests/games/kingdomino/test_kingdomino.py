"""Tests for the Kingdomino game implementation."""

from algorithms.minimax.search import alphabeta_root_scores
from engine.action_policy import ActionPolicyMode, select_actions
from games.kingdomino.board import Board
from games.kingdomino.game import KingdominoGame
from games.kingdomino.scoring import find_domains, kingdomino_winners
from games.kingdomino.state import KingdominoState, Phase
from games.kingdomino.tiles import (
    Terrain,
    Tile,
    TileHalf,
    make_all_tiles,
    terrains_match,
)


class TestTiles:
    def test_make_all_tiles(self):
        tiles = make_all_tiles()
        assert len(tiles) == 48
        ids = [t.tile_id for t in tiles]
        assert sorted(ids) == list(range(1, 49))

    def test_terrain_matching(self):
        assert terrains_match(Terrain.WHEAT, Terrain.WHEAT)
        assert terrains_match(Terrain.CASTLE, Terrain.MINE)
        assert not terrains_match(Terrain.WHEAT, Terrain.FOREST)

    def test_tile_rotation(self):
        tile = make_all_tiles()[0]
        r1 = tile.at_rotation(1)
        assert r1.rotation == 1
        r2 = tile.at_rotation(2)
        assert r2.rotation == 2


class TestBoard:
    def test_initial_board(self):
        board = Board()
        assert (0, 0) in board.grid
        assert board.grid[(0, 0)].half.terrain == Terrain.CASTLE

    def test_place_tile(self):
        board = Board()
        tile = Tile(1, TileHalf(Terrain.WHEAT), TileHalf(Terrain.WHEAT))
        # Place at (1,0) - left half at (1,0), right half at (2,0)
        # Left half at (1,0) is adjacent to castle at (0,0), castle matches all
        assert board.place_tile(tile, 1, 0)
        assert (1, 0) in board.grid
        assert (2, 0) in board.grid
        assert (0, 0) in board.grid  # castle still there

    def test_scoring(self):
        board = Board()
        t1 = Tile(1, TileHalf(Terrain.WHEAT, 1), TileHalf(Terrain.WHEAT))
        board.place_tile(t1, 1, 0)
        domains = find_domains(board)
        wheat_domains = [d for d in domains if d[0] == Terrain.WHEAT]
        assert len(wheat_domains) >= 1

    def test_castle_centered(self):
        board = Board(size=5)
        # Just castle at center - not a 5x5 board yet
        assert not board.is_castle_centered

    def test_valid_placements_match_bruteforce_after_candidate_pruning(self):
        board = Board()
        assert board.place_tile(Tile(101, TileHalf(Terrain.WHEAT), TileHalf(Terrain.WHEAT)), 1, 0)
        assert board.place_tile(Tile(102, TileHalf(Terrain.FOREST), TileHalf(Terrain.WHEAT)), 0, 1)

        def brute_force(tile):
            placements = set()
            lo_x = board.min_x - board.size
            hi_x = board.max_x + board.size
            lo_y = board.min_y - board.size
            hi_y = board.max_y + board.size
            for rotation in range(4):
                rotated = tile.at_rotation(rotation)
                for x in range(lo_x, hi_x + 1):
                    for y in range(lo_y, hi_y + 1):
                        if board.can_place(rotated, x, y):
                            placements.add((x, y, rotation))
            return placements

        for tile in make_all_tiles()[:12]:
            assert set(board.valid_placements(tile)) == brute_force(tile)


class TestState:
    def test_initial_state(self):
        state = KingdominoState(num_players=2, seed=42)
        assert state.phase == Phase.DRAFT
        assert len(state.draft_slots) > 0
        assert not state.is_over

    def test_legal_moves_draft(self):
        state = KingdominoState(num_players=2, seed=42)
        moves = state.legal_moves()
        assert all(m[0] == "SELECT" for m in moves)

    def test_apply_undo_select(self):
        state = KingdominoState(num_players=2, seed=42)
        moves = state.legal_moves()
        pid = state.current_player_id()
        token = state.apply_move(moves[0])
        # After applying, pick index should advance
        state.undo_move(token)
        assert state.current_player_id() == pid


class TestGame:
    @staticmethod
    def _advance_to_placement(game, state):
        while state.phase == Phase.DRAFT:
            game.apply_action(state, game.legal_actions(state)[0])
        while state.phase == Phase.DRAWING_TILES:
            game.apply_action(state, game.chance_outcomes(state)[0][0])
        assert state.phase == Phase.PLACEMENT

    def test_game_interface(self):
        game = KingdominoGame(num_players=2, seed=42)
        assert game.name == "Kingdomino"
        assert game.num_players == 2

        state = game.initial_state()
        assert not game.is_terminal(state)

        actions = game.legal_actions(state)
        assert len(actions) > 0

    def test_full_random_game(self):
        """Run a full game with random actions to verify no crashes."""
        game = KingdominoGame(num_players=2, seed=42)
        state = game.initial_state()
        import random

        r = random.Random(42)
        turns = 0
        while not game.is_terminal(state) and turns < 5000:
            if game.is_chance_node(state):
                outcomes = game.chance_outcomes(state)
                action = outcomes[r.randrange(len(outcomes))][0]
                game.apply_action(state, action)
                turns += 1
                continue
            actions = game.legal_actions(state)
            if not actions:
                break
            action = r.choice(actions)
            game.apply_action(state, action)
            turns += 1
        assert game.is_terminal(state)
        rewards = game.rewards(state)
        assert 0 in rewards

    def test_terminal_rewards_use_official_tie_breakers_and_binary_win_share(self):
        game = KingdominoGame(num_players=3)

        class TerminalState:
            is_over = True

            def get_scores(self):
                return {
                    0: {"total": 20, "domains": [(1, 4, 2, 8)]},
                    1: {"total": 20, "domains": [(1, 5, 1, 5)]},
                    2: {"total": 19, "domains": [(1, 9, 4, 36)]},
                }

        state = TerminalState()
        assert kingdomino_winners(state.get_scores()) == (1,)
        assert game.rewards(state) == {0: 0.0, 1: 1.0, 2: 0.0}

    def test_exact_post_tiebreak_draw_uses_half_win_share(self):
        game = KingdominoGame(num_players=2)

        class TerminalState:
            is_over = True

            def get_scores(self):
                return {
                    0: {"total": 20, "domains": [(1, 5, 2, 10)]},
                    1: {"total": 20, "domains": [(2, 5, 2, 10)]},
                }

        state = TerminalState()
        assert kingdomino_winners(state.get_scores()) == (0, 1)
        assert game.rewards(state) == {0: 0.5, 1: 0.5}

    def test_exact_equivalence_reduces_symmetric_initial_placements(self):
        game = KingdominoGame(num_players=2, seed=42)
        state = game.initial_state()
        self._advance_to_placement(game, state)
        full = game.legal_actions(state)

        selection = select_actions(game, state, mode=ActionPolicyMode.GUARDED)

        assert selection.filter_applied
        assert 0 < len(selection.actions) < len(full)
        representative_keys = {
            game.search_action_equivalence_key(state, game.current_player(state), action)
            for action in selection.actions
        }
        assert len(representative_keys) == len(selection.actions)

    def test_general_sum_search_reports_beam_maxn_metadata(self):
        game = KingdominoGame(num_players=2, seed=42)
        result = alphabeta_root_scores(game, game.initial_state(), depth=1)

        assert result.metadata["search_mode"] == "maxn_beam"
        assert result.metadata["maxn_beam_width"] == 12

    def test_render(self):
        game = KingdominoGame(num_players=2, seed=42)
        state = game.initial_state()
        text = game.render_state(state)
        assert "Turn" in text
        assert "Draft" in text
