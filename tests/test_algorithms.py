"""Tests for algorithm implementations."""

import pytest

import algorithms.mcts.search as mcts_search_module
from algorithms.evolutionary.genetic import GeneticOptimizer, Individual
from algorithms.mcts.search import MCTSSearch
from algorithms.minimax.search import (
    alphabeta_iterative_deepening,
    alphabeta_root_scores,
    alphabeta_search,
    minimax_search,
)
from algorithms.search_result import SearchResult
from games.four_in_a_row.game import FourInARowGame
from games.schotten_totten.game import SchottenTottenGame


class TestMinimax:
    def test_returns_legal_action(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        action = minimax_search(game, state, depth=1)
        assert action in game.legal_actions(state)

    def test_alphabeta_returns_legal_action(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        action = alphabeta_search(game, state, depth=2)
        assert action in game.legal_actions(state)

    def test_alphabeta_root_scores_cover_legal_actions(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        legal = set(game.legal_actions(state))
        result = alphabeta_root_scores(game, state, depth=1)
        assert isinstance(result, SearchResult)
        assert result.chosen_action in legal
        assert set(result.action_scores) == legal
        assert result.root_value is not None
        assert result.node_count > 0

    def test_alphabeta_iterative_deepening_returns_legal_action(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        result = alphabeta_iterative_deepening(
            game,
            state,
            max_depth=2,
            time_limit_sec=0.25,
            use_transposition_table=True,
        )
        assert result.chosen_action in game.legal_actions(state)
        assert result.metadata["algo"] == "alphabeta_iterative"
        assert result.metadata["completed_depth"] >= 1

    def test_alphabeta_transposition_table_records_hits_on_reused_states(self):
        from games.four_in_a_row.game import FourInARowGame

        game = FourInARowGame()
        state = game.initial_state()
        result = alphabeta_root_scores(
            game,
            state,
            depth=5,
            use_transposition_table=True,
        )
        assert result.chosen_action in game.legal_actions(state)
        assert result.metadata["tt_stores"] > 0

    def test_alphabeta_transposition_table_matches_uncached_stochastic_search(self):
        from games.kingdomino.game import KingdominoGame

        game = KingdominoGame(seed=7)
        state = game.initial_state()
        while game.is_chance_node(state):
            game.apply_action(state, game.chance_outcomes(state)[0][0])

        uncached = alphabeta_root_scores(
            game,
            state,
            depth=4,
            use_transposition_table=False,
        )
        cached = alphabeta_root_scores(
            game,
            state,
            depth=4,
            use_transposition_table=True,
        )

        assert cached.chosen_action == uncached.chosen_action
        assert cached.action_scores.keys() == uncached.action_scores.keys()
        for action, score in uncached.action_scores.items():
            assert cached.action_scores[action].value == pytest.approx(score.value)


class TestMCTS:
    def test_invalid_iteration_budget_requires_positive_time_limit(self):
        with pytest.raises(ValueError, match="iterations"):
            MCTSSearch(iterations=0)

    def test_non_positive_time_limit_is_rejected(self):
        with pytest.raises(ValueError, match="time_limit_sec"):
            MCTSSearch(iterations=10, time_limit_sec=0.0)
        with pytest.raises(ValueError, match="time_limit_sec"):
            MCTSSearch(iterations=10, time_limit_sec=-0.1)

    def test_returns_legal_action(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        mcts = MCTSSearch(iterations=50, seed=1)
        action = mcts.search(game, state)
        assert action in game.legal_actions(state)

    def test_time_limited(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        mcts = MCTSSearch(iterations=100000, time_limit_sec=0.1, seed=1)
        action = mcts.search(game, state)
        assert action in game.legal_actions(state)

    def test_search_result_reports_root_visits(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        mcts = MCTSSearch(iterations=20, seed=1)
        result = mcts.search_result(game, state)
        assert result.chosen_action in game.legal_actions(state)
        assert set(result.action_scores) == set(game.legal_actions(state))
        assert result.simulation_count == 20
        assert result.node_count > 0

    def test_time_budget_zero_simulation_fallback_returns_legal_action(self, monkeypatch):
        game = FourInARowGame()
        state = game.initial_state()
        ticks = iter([0.0, 0.0, 1.0, 1.0, 1.0])
        monkeypatch.setattr(
            mcts_search_module.time,
            "perf_counter",
            lambda: next(ticks),
        )

        result = MCTSSearch(
            iterations=0,
            time_limit_sec=0.5,
            seed=1,
        ).search_result(game, state)

        assert result.chosen_action in game.legal_actions(state)
        assert result.simulation_count == 0
        assert result.metadata["zero_simulation_fallback"] is True
        assert result.metadata["fallback_reason"] == "time_budget_expired_before_expansion"
        assert result.metadata["forced_action"] is False
        assert result.metadata["single_legal_action"] is False

    def test_forced_action_reports_single_legal_action_when_only_one_move_remains(self):
        game = FourInARowGame()
        state = game.initial_state()
        for col in range(6):
            for row in range(state.rows):
                state.grid[row][col] = 1 if (row + col) % 2 == 0 else 2
        state.grid[5][6] = 1
        state.grid[4][6] = 1
        state.grid[3][6] = 1
        state.current = 0

        result = MCTSSearch(iterations=5, seed=1).search_result(game, state)

        assert game.legal_actions(state) == [6]
        assert result.chosen_action == 6
        assert result.metadata["forced_action"] is True
        assert result.metadata["single_legal_action"] is True


class TestGenetic:
    def test_basic_optimization(self):
        def fitness(config):
            return -((config["x"] - 3.0) ** 2 + (config["y"] - 5.0) ** 2)

        optimizer = GeneticOptimizer(
            base_config={"x": 0.0, "y": 0.0},
            fitness_fn=fitness,
            population_size=10,
            generations=5,
            seed=42,
        )
        best = optimizer.run(verbose=False)
        assert best.fitness > -100

    def test_individual_mutate(self):
        import random
        ind = Individual(config={"a": 1.0, "b": 2.0})
        ind.mutate(1.0, 0.1, random.Random(42))
        # At least one value should have changed
        assert ind.config["a"] != 1.0 or ind.config["b"] != 2.0
