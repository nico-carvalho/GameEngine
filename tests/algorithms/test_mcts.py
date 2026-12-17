import pytest

import algorithms.mcts.search as mcts_search_module
from algorithms.mcts.search import MCTSSearch
from games.four_in_a_row.game import FourInARowGame
from games.schotten_totten.game import SchottenTottenGame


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
