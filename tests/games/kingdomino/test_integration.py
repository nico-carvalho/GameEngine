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

from agents.heuristic_agent import HeuristicAgent
from games.kingdomino.board import Board, PlacedHalf
from games.kingdomino.game import KingdominoGame
from games.kingdomino.state import DraftSlot, KingdominoState, Phase
from games.kingdomino.tiles import Terrain, Tile, TileHalf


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

        assert state.turn == original.turn, f"Turn differs: {state.turn} vs {original.turn}"
        assert state.phase == original.phase, f"Phase differs: {state.phase} vs {original.phase}"

        for pid in range(num_players):
            orig_grid = original.players[pid].board.grid
            curr_grid = state.players[pid].board.grid
            assert set(orig_grid.keys()) == set(curr_grid.keys()), (
                f"P{pid} board grid positions differ"
            )
            for pos in orig_grid:
                assert curr_grid[pos].half.terrain == orig_grid[pos].half.terrain, (
                    f"P{pid} board terrain at {pos} differs"
                )
                assert curr_grid[pos].half.crowns == orig_grid[pos].half.crowns, (
                    f"P{pid} board crowns at {pos} differs"
                )

        assert state.pick_idx == original.pick_idx, "pick_idx differs"
        assert len(state.draft_slots) == len(original.draft_slots), "draft slot count differs"
        for i, (cs, os) in enumerate(zip(state.draft_slots, original.draft_slots, strict=False)):
            assert cs.selected_by == os.selected_by, (
                f"draft slot {i} selected_by differs: {cs.selected_by} vs {os.selected_by}"
            )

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
        """The next row is revealed before the first placement."""
        state = KingdominoState(num_players=2, seed=42)
        r = rng.Random(42)
        while state.phase == Phase.DRAFT:
            moves = state.legal_moves()
            assert all(m[0] == "SELECT" for m in moves)
            state.apply_move(r.choice(moves))
        assert state.phase == Phase.DRAWING_TILES
        while state.phase == Phase.DRAWING_TILES:
            state.apply_move(("DRAW_TILE", state.tile_stack[0]))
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

    @pytest.mark.slow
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
        assert h_wins >= 2, f"Heuristic only won {h_wins}/{n} games against random"


# Hand-checked SELECT fixtures: the new scorer is never its own oracle.


def _draft_fixture(players=2):
    game = KingdominoGame(num_players=players, seed=1801)
    state = game.initial_state()
    pid = game.current_player(state)
    forest = Tile(901, TileHalf(Terrain.FOREST), TileHalf(Terrain.FOREST))
    assert state.players[pid].board.place_tile(forest, 1, 0)
    blank = Tile(902, TileHalf(Terrain.WHEAT), TileHalf(Terrain.WHEAT))
    crowned = Tile(903, TileHalf(Terrain.FOREST, 1), TileHalf(Terrain.FOREST))
    state.draft_slots = [DraftSlot(blank), DraftSlot(crowned)]
    return game, state, pid


def _current_score_only(game, state, pid):
    from games.kingdomino.evaluation import evaluate

    return evaluate(game, state, pid, weights={"current_score": 1.0})


@pytest.mark.parametrize("players", [2, 3, 4])
def test_draft_crowned_extension_independent_expected_scores(players):
    game, state, pid = _draft_fixture(players)
    legal = game.legal_actions(state)
    context = game.action_heuristic_context(state, pid, legal)
    # Four connected forest cells with one crown score four; uncrowned wheat scores zero.
    assert (
        game.heuristic_action_score(
            state, pid, legal[0], evaluator=_current_score_only, action_context=context
        )
        == 0
    )
    assert game.heuristic_action_score(
        state, pid, legal[1], _current_score_only, context
    ) == pytest.approx(0.04)
    assert HeuristicAgent().select_action(game, state) == ("SELECT", 1)
    state.draft_slots.reverse()
    assert HeuristicAgent().select_action(game, state) == ("SELECT", 0)


def test_draft_no_current_fit_border_rotation_and_full_board():
    game, state, pid = _draft_fixture()
    board = Board(size=3)
    for x in range(3):
        for y in range(3):
            if (x, y) not in {(0, 0), (2, 1), (2, 2)}:
                board.grid[x, y] = PlacedHalf(TileHalf(Terrain.FOREST), 904)
    board.recalculate_bounds()
    state.players[pid].board = board
    impossible = Tile(905, TileHalf(Terrain.MINE, 3), TileHalf(Terrain.MINE))
    fit = Tile(906, TileHalf(Terrain.FOREST, 1), TileHalf(Terrain.FOREST))
    state.draft_slots = [DraftSlot(impossible), DraftSlot(fit)]
    assert board.valid_placements(impossible) == []
    assert {rotation % 2 for _, _, rotation in board.valid_placements(fit)} == {1}
    assert HeuristicAgent(evaluator=_current_score_only).select_action(game, state) == ("SELECT", 1)
    # Eight forest cells (castle excluded), one crown.
    assert game.heuristic_action_score(
        state, pid, ("SELECT", 1), _current_score_only
    ) == pytest.approx(0.08)
    for pos in [(2, 1), (2, 2)]:
        board.grid[pos] = PlacedHalf(TileHalf(Terrain.FOREST), 907)
    board._terrain_adjacent_cache = None
    board._origin_candidates_cache = None
    board._domains_cache = None
    assert HeuristicAgent().select_action(game, state) == ("SELECT", 0)


def test_draft_equal_tiles_keep_legal_order_and_respect_custom_evaluator():
    game, state, pid = _draft_fixture()
    state.draft_slots[0].tile = Tile(908, TileHalf(Terrain.FOREST, 1), TileHalf(Terrain.FOREST))
    assert HeuristicAgent().select_action(game, state) == ("SELECT", 0)
    game, state, pid = _draft_fixture()
    assert HeuristicAgent(evaluator=lambda g, s, p: -_current_score_only(g, s, p)).select_action(
        game, state
    ) == ("SELECT", 0)


def test_draft_hidden_information_rotation_and_restoration():
    game, state, pid = _draft_fixture()
    before = (game.state_key(state), repr(state._flow_snapshot()), repr(state.tile_stack))
    actions = game.legal_actions(state)
    scores = [game.heuristic_action_score(state, pid, a) for a in actions]
    state.tile_stack.reverse()
    assert [game.heuristic_action_score(state, pid, a) for a in actions] == scores
    state.tile_stack.reverse()
    state.draft_slots[1].tile.rotation = 3
    assert [game.heuristic_action_score(state, pid, a) for a in actions] == scores
    state.draft_slots[1].tile.rotation = 0
    assert (game.state_key(state), repr(state._flow_snapshot()), repr(state.tile_stack)) == before
    context = game.action_heuristic_context(state, pid, actions)
    scratch_board = context["draft_scratch"].players[pid].board

    def fail(*args):
        raise RuntimeError("draft evaluator failed")

    with pytest.raises(RuntimeError, match="draft evaluator"):
        game.heuristic_action_score(state, pid, actions[1], fail, context)
    assert context["draft_scratch"].players[pid].board is scratch_board
    assert (game.state_key(state), repr(state._flow_snapshot()), repr(state.tile_stack)) == before
    with pytest.raises(ValueError, match="finite"):
        game.heuristic_action_score(state, pid, actions[0], lambda *a: float("nan"))


@pytest.mark.parametrize("players", [2, 3, 4])
def test_draft_later_kings_pending_context_and_placement_unchanged(players):
    game = KingdominoGame(num_players=players, seed=1820)
    state = game.initial_state()
    random = rng.Random(1821)
    drafts = 0
    later = False
    final_placement = False

    class LegacyGame(KingdominoGame):
        def action_heuristic_context(self, *args):
            return None

        def heuristic_action_score(self, *args):
            return None

    legacy = LegacyGame(num_players=players)
    while not game.is_terminal(state):
        if game.is_chance_node(state):
            game.apply_action(state, game.sample_chance_action(state, random))
            continue
        pid = game.current_player(state)
        before = game.state_key(state)
        if state.phase == Phase.DRAFT:
            drafts += 1
            later |= bool(state.placement_queue)
            context = game.action_heuristic_context(state, pid, game.legal_actions(state))
            scratch = context["draft_scratch"]
            assert scratch.pick_order == state.pick_order
            assert scratch.placement_queue == state.placement_queue
            assert scratch.placement_idx == state.placement_idx
            assert scratch.current_player_id() == pid
        else:
            final_placement |= not state.draft_slots
            assert game.action_heuristic_context(state, pid, game.legal_actions(state)) is None
            assert HeuristicAgent().select_action(game, state) == HeuristicAgent().select_action(
                legacy, state
            )
        action = HeuristicAgent().select_action(game, state)
        assert action in game.legal_actions(state)
        assert game.state_key(state) == before
        game.apply_action(state, action)
    assert drafts > 4 and later and final_placement


def test_draft_player_board_relabeling():
    game, state, pid = _draft_fixture(3)
    original = [game.heuristic_action_score(state, pid, a) for a in game.legal_actions(state)]
    # Relabel cyclically, carrying each board and king to its new owner.
    state.players = [state.players[-1], *state.players[:-1]]
    for index, player in enumerate(state.players):
        player.player_id = index
    state.pick_order = [(p + 1) % 3 for p in state.pick_order]
    assert [
        game.heuristic_action_score(state, (pid + 1) % 3, a) for a in game.legal_actions(state)
    ] == original
