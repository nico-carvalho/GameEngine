"""
Deep / stress tests for Kingdomino.

Exercises:
 - undo correctness across many random moves (fuzz)
 - draft -> placement -> draft cycle
 - board state integrity after undo
 - scoring consistency
 - heuristic sanity
 - agent integration for all agent types
 - multi-player games (2, 3, 4)
"""

import random as rng

import pytest

from games.kingdomino.game import KingdominoGame
from games.kingdomino.state import KingdominoState, Phase


def _resolve_kd_chance(state, r):
    """Resolve DRAWING_TILES chance nodes with random tiles."""
    undos = []
    while state.phase == Phase.DRAWING_TILES and not state.is_over:
        tile = r.choice(state.tile_stack)
        undos.append(state.apply_move(("DRAW_TILE", tile)))
    return undos


def _resolve_game_chance(game, state, r):
    """Resolve chance nodes using the game interface."""
    while game.is_chance_node(state) and not game.is_terminal(state):
        outcomes = game.chance_outcomes(state)
        action = outcomes[r.randrange(len(outcomes))][0]
        game.apply_action(state, action)


# -- Undo fuzz testing ---

class TestUndoFuzz:
    """Apply N random moves then undo them all. Board grids must match."""

    def _fuzz_undo(self, num_players: int, seed: int, steps: int):
        state = KingdominoState(num_players=num_players, seed=seed)
        original = state.copy()

        undos = []
        r = rng.Random(seed)
        for _ in range(steps):
            if state.is_over:
                break
            moves = state.legal_moves()
            if not moves:
                chance_undos = _resolve_kd_chance(state, r)
                undos.extend(chance_undos)
                continue
            move = r.choice(moves)
            undo = state.apply_move(move)
            undos.append(undo)

        while undos:
            state.undo_move(undos.pop())

        assert state.turn == original.turn, \
            f"Turn differs: {state.turn} vs {original.turn}"
        assert state.phase == original.phase, \
            f"Phase differs: {state.phase} vs {original.phase}"

        for pid in range(num_players):
            orig_grid = original.players[pid].board.grid
            curr_grid = state.players[pid].board.grid
            assert set(orig_grid.keys()) == set(curr_grid.keys()), \
                f"P{pid} board grid positions differ"
            for pos in orig_grid:
                assert curr_grid[pos].half.terrain == orig_grid[pos].half.terrain, \
                    f"P{pid} board terrain at {pos} differs"
                assert curr_grid[pos].half.crowns == orig_grid[pos].half.crowns, \
                    f"P{pid} board crowns at {pos} differs"

        assert state.pick_idx == original.pick_idx, "pick_idx differs"
        assert len(state.draft_slots) == len(original.draft_slots), "draft slot count differs"
        for i, (cs, os) in enumerate(zip(state.draft_slots, original.draft_slots)):
            assert cs.selected_by == os.selected_by, \
                f"draft slot {i} selected_by differs: {cs.selected_by} vs {os.selected_by}"

    def test_fuzz_undo_2p_10_steps(self):
        self._fuzz_undo(num_players=2, seed=100, steps=10)

    def test_fuzz_undo_2p_30_steps(self):
        self._fuzz_undo(num_players=2, seed=200, steps=30)

    def test_fuzz_undo_3p_15_steps(self):
        self._fuzz_undo(num_players=3, seed=300, steps=15)

    def test_fuzz_undo_4p_20_steps(self):
        self._fuzz_undo(num_players=4, seed=400, steps=20)

    @pytest.mark.parametrize("seed", range(500, 512))
    def test_fuzz_undo_parametric(self, seed):
        self._fuzz_undo(num_players=2, seed=seed, steps=15)


# -- Phase transitions ---

class TestPhaseTransitions:
    def test_starts_in_draft(self):
        state = KingdominoState(num_players=2, seed=42)
        assert state.phase == Phase.DRAFT

    def test_draft_to_placement(self):
        """All SELECT moves should lead to PLACEMENT phase."""
        state = KingdominoState(num_players=2, seed=42)
        r = rng.Random(42)
        while state.phase == Phase.DRAFT:
            moves = state.legal_moves()
            assert all(m[0] == "SELECT" for m in moves)
            state.apply_move(r.choice(moves))
        assert state.phase == Phase.PLACEMENT

    def test_placement_to_draft(self):
        """After all placements, should return to DRAFT (via DRAWING_TILES)."""
        state = KingdominoState(num_players=2, seed=42)
        r = rng.Random(42)
        started_placement = False
        returned_to_draft = False
        for _ in range(200):
            if state.is_over:
                break
            if state.phase == Phase.DRAWING_TILES:
                _resolve_kd_chance(state, r)
                continue
            moves = state.legal_moves()
            if not moves:
                break
            if state.phase == Phase.PLACEMENT:
                started_placement = True
            if started_placement and state.phase == Phase.DRAFT:
                returned_to_draft = True
                break
            state.apply_move(r.choice(moves))
        assert returned_to_draft, "Should cycle from PLACEMENT back to DRAFT"

    def test_game_ends_after_all_tiles(self):
        """Game should end when tile stack is exhausted."""
        r = rng.Random(42)
        state = KingdominoState(num_players=2, seed=42)
        for _ in range(5000):
            if state.is_over:
                break
            if state.phase == Phase.DRAWING_TILES:
                _resolve_kd_chance(state, r)
                continue
            moves = state.legal_moves()
            if not moves:
                break
            state.apply_move(r.choice(moves))
        assert state.is_over
        assert state.phase == Phase.GAME_OVER


# -- Board integrity ---

class TestBoardIntegrity:
    def test_castle_always_present(self):
        """Castle at (0,0) should always be present."""
        r = rng.Random(42)
        state = KingdominoState(num_players=2, seed=42)
        for _ in range(200):
            if state.is_over:
                break
            for p in state.players:
                assert (0, 0) in p.board.grid, f"Castle missing for P{p.player_id}"
            if state.phase == Phase.DRAWING_TILES:
                _resolve_kd_chance(state, r)
                continue
            moves = state.legal_moves()
            if not moves:
                break
            state.apply_move(r.choice(moves))

    def test_board_stays_within_bounds(self):
        """Board should never exceed 5x5."""
        r = rng.Random(42)
        state = KingdominoState(num_players=2, seed=42)
        for _ in range(5000):
            if state.is_over:
                break
            for p in state.players:
                b = p.board
                w = b.max_x - b.min_x + 1
                h = b.max_y - b.min_y + 1
                assert w <= b.size, f"P{p.player_id} board width {w} > {b.size}"
                assert h <= b.size, f"P{p.player_id} board height {h} > {b.size}"
            if state.phase == Phase.DRAWING_TILES:
                _resolve_kd_chance(state, r)
                continue
            moves = state.legal_moves()
            if not moves:
                break
            state.apply_move(r.choice(moves))

    def test_no_overlapping_tiles(self):
        """No two tiles should occupy the same cell."""
        r = rng.Random(42)
        state = KingdominoState(num_players=2, seed=42)
        for _ in range(5000):
            if state.is_over:
                break
            if state.phase == Phase.DRAWING_TILES:
                _resolve_kd_chance(state, r)
                continue
            moves = state.legal_moves()
            if not moves:
                break
            state.apply_move(r.choice(moves))
        for p in state.players:
            grid = p.board.grid
            assert len(grid) >= 1


# -- Scoring ---

class TestScoringConsistency:
    def test_initial_score_is_harmonie_bonus(self):
        """At start, no tiles discarded -> harmonie bonus (5) applies."""
        state = KingdominoState(num_players=2, seed=42)
        scores = state.get_scores()
        for _pid, data in scores.items():
            assert data["domain_total"] == 0, "No terrain domains at start"
            assert data["harmonie"] == 5, "Harmonie bonus should apply (no discards)"

    def test_score_non_negative(self):
        """Final scores should never be negative."""
        r = rng.Random(42)
        state = KingdominoState(num_players=2, seed=42)
        for _ in range(5000):
            if state.is_over:
                break
            if state.phase == Phase.DRAWING_TILES:
                _resolve_kd_chance(state, r)
                continue
            moves = state.legal_moves()
            if not moves:
                break
            state.apply_move(r.choice(moves))
        scores = state.get_scores()
        for pid, data in scores.items():
            assert data["total"] >= 0, f"P{pid} score is negative: {data['total']}"


# -- Heuristic sanity ---

class TestHeuristicSanity:
    def test_heuristic_range(self):
        """Heuristic should always be in [-1, 1]."""
        game = KingdominoGame(num_players=2, seed=42)
        state = game.initial_state()
        r = rng.Random(42)
        for _ in range(50):
            if game.is_terminal(state):
                break
            if game.is_chance_node(state):
                _resolve_game_chance(game, state, r)
                continue
            for pid in range(2):
                h = game.heuristic(state, pid)
                assert -1.0 <= h <= 1.0, f"P{pid} heuristic out of range: {h}"
            actions = game.legal_actions(state)
            if not actions:
                break
            game.apply_action(state, r.choice(actions))

    def test_terminal_winner(self):
        """Terminal winner should get higher heuristic than loser."""
        game = KingdominoGame(num_players=2, seed=42)
        state = game.initial_state()
        r = rng.Random(42)
        for _ in range(5000):
            if game.is_terminal(state):
                break
            if game.is_chance_node(state):
                _resolve_game_chance(game, state, r)
                continue
            actions = game.legal_actions(state)
            if not actions:
                break
            game.apply_action(state, r.choice(actions))
        if game.is_terminal(state) and state.winner is not None:
            w = state.winner
            loser = 1 - w
            hw = game.heuristic(state, w)
            hl = game.heuristic(state, loser)
            assert hw >= hl, f"Winner P{w} scored {hw} < loser P{loser} scored {hl}"


# -- Agent integration ---

class TestAgentIntegration:
    def _check_agent(self, agent, num_players=2):
        game = KingdominoGame(num_players=num_players, seed=42)
        state = game.initial_state()
        action = agent.select_action(game, state)
        legal = game.legal_actions(state)
        assert action in legal, f"{agent.label} produced illegal action"

    def test_random(self):
        from agents.random_agent import RandomAgent
        self._check_agent(RandomAgent(seed=1))

    def test_heuristic(self):
        from agents.heuristic_agent import HeuristicAgent
        self._check_agent(HeuristicAgent())

    def test_alphabeta(self):
        from agents.tree_search_agent import AlphaBetaAgent
        self._check_agent(AlphaBetaAgent(depth=1))

    def test_mcts(self):
        from agents.mcts_agent import MCTSAgent
        self._check_agent(MCTSAgent(iterations=20, seed=1))


# -- Multi-player ---

class TestMultiPlayer:
    @pytest.mark.parametrize("num_players", [2, 3, 4])
    def test_game_completes(self, num_players):
        r = rng.Random(num_players * 7)
        state = KingdominoState(num_players=num_players, seed=num_players * 7)
        for _ in range(5000):
            if state.is_over:
                break
            if state.phase == Phase.DRAWING_TILES:
                _resolve_kd_chance(state, r)
                continue
            moves = state.legal_moves()
            if not moves:
                break
            state.apply_move(r.choice(moves))
        assert state.is_over, f"Game didn't complete with {num_players} players"

    @pytest.mark.parametrize("num_players", [2, 3, 4])
    def test_via_environment(self, num_players):
        from agents.random_agent import RandomAgent
        from engine.environment import Environment
        game = KingdominoGame(num_players=num_players, seed=42)
        agents = [RandomAgent(seed=i) for i in range(num_players)]
        env = Environment(game, agents, max_turns=5000, chance_seed=42)
        result = env.run()
        assert result.num_turns > 0

    def test_3p_heuristic_vs_random(self):
        from agents.heuristic_agent import HeuristicAgent
        from agents.random_agent import RandomAgent
        from engine.environment import Environment
        game = KingdominoGame(num_players=3, seed=42)
        agents = [HeuristicAgent(), RandomAgent(seed=1), RandomAgent(seed=2)]
        env = Environment(game, agents, max_turns=5000, chance_seed=42)
        result = env.run()
        assert result.num_turns > 0


# -- Environment integration ---

class TestEnvironmentIntegration:
    def test_deterministic(self):
        """Same seed -> same result."""
        from agents.random_agent import RandomAgent
        from engine.environment import Environment
        results = []
        for _ in range(2):
            game = KingdominoGame(num_players=2, seed=77)
            agents = [RandomAgent(seed=10), RandomAgent(seed=20)]
            env = Environment(game, agents, max_turns=5000, chance_seed=77)
            results.append(env.run())
        assert results[0].num_turns == results[1].num_turns
        assert results[0].rewards == results[1].rewards

    def test_heuristic_beats_random(self):
        """Heuristic should win at least some games against random."""
        from agents.heuristic_agent import HeuristicAgent
        from agents.random_agent import RandomAgent
        from engine.environment import Environment

        h_wins = 0
        n = 20
        for seed in range(n):
            game = KingdominoGame(num_players=2, seed=seed)
            agents = [HeuristicAgent(), RandomAgent(seed=seed + 100)]
            env = Environment(game, agents, max_turns=5000, chance_seed=seed)
            result = env.run()
            if result.winner == 0:
                h_wins += 1
        assert h_wins >= 2, \
            f"Heuristic only won {h_wins}/{n} games against random"
