import pytest

from algorithms.minimax.search import (
    alphabeta_iterative_deepening,
    alphabeta_root_scores,
    alphabeta_search,
    minimax_search,
)
from algorithms.search_result import SearchResult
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
