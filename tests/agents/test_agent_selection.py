"""Tests for agent implementations."""

import pytest

from agents.belief_alphabeta_agent import BeliefAlphaBetaAgent
from agents.defaults import create_agent
from agents.heuristic_agent import HeuristicAgent
from agents.is_puct_agent import InformationSetPUCTAgent
from agents.mcts_agent import MCTSAgent
from agents.model_catalog import MODEL_CATALOG, model_keys
from agents.random_agent import RandomAgent
from agents.rl_agent import RLAgent, TacticalGuardedRLAgent
from agents.tree_search_agent import AlphaBetaAgent, MinimaxAgent
from games.four_in_a_row.game import FourInARowGame
from games.schotten_totten.game import SchottenTottenGame


class TestRandomAgent:
    @pytest.mark.slow
    def test_selects_legal_action(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        agent = RandomAgent(seed=1)
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state)


class TestHeuristicAgent:
    @pytest.mark.slow
    def test_selects_legal_action(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        agent = HeuristicAgent()
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state)
        stats = agent.last_search_stats()
        assert stats is not None
        assert stats.extra["algo"] == "heuristic"
        assert stats.extra["selector_mode"] == "heuristic_evaluator"
        assert stats.extra["forced_action"] is False

    def test_single_heuristic_factory_selects_legal_action(self):
        game = FourInARowGame()
        state = game.initial_state()
        agent = create_agent("heuristic", game=game)

        action = agent.select_action(game, state)

        assert action in game.legal_actions(state)
        assert agent.label == "Heuristic"

    def test_forced_action_is_labeled(self):
        game = FourInARowGame()
        state = game.initial_state()
        for col in [0, 6, 1, 6, 2, 5]:
            state.apply_move(col)
        agent = HeuristicAgent()

        assert agent.select_action(game, state) == 3
        stats = agent.last_search_stats()
        assert stats is not None
        assert stats.extra["selector_mode"] == "forced_action"
        assert stats.extra["forced_action"] is True


class TestAlphaBetaAgent:
    @pytest.mark.slow
    def test_selects_legal_action(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        agent = AlphaBetaAgent(depth=1)
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state)
        stats = agent.last_search_stats()
        assert stats is not None
        assert stats.extra["algo"] == "alphabeta"
        assert stats.extra["selector_mode"] == "alphabeta"
        assert stats.extra["forced_action"] is False
        assert stats.extra["completed_depth"] == 1
        assert "chance_outcome_mode" in stats.extra


class TestMinimaxAgent:
    def test_metadata_reports_canonical_fields(self):
        game = FourInARowGame()
        state = game.initial_state()
        agent = MinimaxAgent(depth=1)

        action = agent.select_action(game, state)

        assert action in game.legal_actions(state)
        stats = agent.last_search_stats()
        assert stats is not None
        assert stats.extra["algo"] == "minimax"
        assert stats.extra["selector_mode"] == "minimax"
        assert stats.extra["forced_action"] is False
        assert stats.extra["depth"] == 1
        assert "leaf_value_source" in stats.extra


class TestMCTSAgent:
    @pytest.mark.slow
    def test_selects_legal_action(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        agent = MCTSAgent(iterations=50, seed=1)
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state)


class TestBeliefAlphaBetaAgent:
    @pytest.mark.slow
    def test_selects_legal_action(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        agent = BeliefAlphaBetaAgent(depth=1, num_worlds=2, seed=1)
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state)
        stats = agent.last_search_stats()
        assert stats is not None
        assert stats.extra["algo"] == "belief_alphabeta"
        assert stats.extra["selector_mode"] == "belief_alphabeta"
        assert stats.extra["forced_action"] is False
        assert stats.extra["depth"] == 1
        assert stats.extra["samples_used"] == 2

    def test_collapses_to_one_world_on_perfect_information_games(self):
        game = FourInARowGame()
        state = game.initial_state()
        agent = BeliefAlphaBetaAgent(depth=1, num_worlds=8, seed=1)
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state)

        stats = agent.last_search_stats()
        result = agent.last_search_result()
        assert stats is not None
        assert result is not None
        assert stats.iterations == 1
        assert stats.extra["samples_used"] == 1
        assert result.metadata["effective_num_worlds"] == 1

    def test_single_legal_action_metadata_is_preserved(self):
        game = FourInARowGame()
        state = game.initial_state()
        for col in range(6):
            for row in range(state.rows):
                state.grid[row][col] = 1 if (row + col) % 2 == 0 else 2
        state.current = 0
        agent = BeliefAlphaBetaAgent(depth=1, num_worlds=2, seed=1)

        action = agent.select_action(game, state)

        assert action == 6
        stats = agent.last_search_stats()
        assert stats is not None
        assert stats.extra["selector_mode"] == "single_legal_action"
        assert stats.extra["single_legal_action"] is True


class TestInformationSetPUCTAgent:
    @pytest.mark.slow
    def test_selects_legal_action(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        agent = InformationSetPUCTAgent(iterations=5, seed=1)
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state)
        stats = agent.last_search_stats()
        assert stats is not None
        assert stats.extra["algo"] == "is_puct"
        assert stats.extra["selector_mode"] == "is_puct"
        assert stats.extra["forced_action"] is False
        assert stats.extra["single_legal_action"] is False
        assert stats.extra["search_result"].metadata["tree_nodes"] >= 1
        assert "rollout_avg_depth" in stats.extra
        assert "chance_samples" in stats.extra
        assert "root_legal_coverage" in stats.extra

    def test_uses_public_information_tree(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        agent = InformationSetPUCTAgent(iterations=20, seed=1)
        agent.select_action(game, state)
        stats = agent.last_search_stats()
        result = stats.extra["search_result"]
        assert result.metadata["tree_nodes"] >= 1
        assert result.metadata["information_state_key"][1] == game.information_state_key(
            state,
            0,
        )

    def test_reuses_particle_bank_and_tracks_action_availability(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        agent = InformationSetPUCTAgent(
            iterations=8,
            particle_count=4,
            rollout_truncation_depth=1,
            seed=1,
        )

        agent.select_action(game, state)
        result = agent.last_search_result()

        assert result is not None
        assert result.metadata["particle_count"] == 4
        assert result.metadata["particle_reuses"] == 4
        root = agent._tree[result.metadata["information_state_key"]]
        assert all(edge.availability == 8 for edge in root.edges.values())

    def test_action_filter_limits_root_actions(self):
        game = FourInARowGame()
        state = game.initial_state()
        agent = InformationSetPUCTAgent(
            iterations=5,
            seed=1,
            action_filter=lambda _game, _state, _player, legal: [legal[2]],
        )

        action = agent.select_action(game, state)
        result = agent.last_search_result()

        assert action == 2
        assert result is not None
        assert set(result.action_scores) == {2}
        assert result.metadata["action_filter"] is True
        assert result.metadata["root_legal_count"] == 7
        assert result.metadata["root_filtered_count"] == 1
        assert result.metadata["compatibility_mode"] is True

    def test_action_filter_falls_back_when_empty(self):
        game = FourInARowGame()
        state = game.initial_state()
        agent = InformationSetPUCTAgent(
            iterations=2,
            seed=1,
            action_filter=lambda _game, _state, _player, _legal: [],
        )

        action = agent.select_action(game, state)
        result = agent.last_search_result()

        assert action in game.legal_actions(state)
        assert result is not None
        assert set(result.action_scores) == set(game.legal_actions(state))
        assert result.metadata["root_filter_fallback"] is True

    def test_action_filter_cannot_return_illegal_action(self):
        game = FourInARowGame()
        state = game.initial_state()
        agent = InformationSetPUCTAgent(
            iterations=2,
            seed=1,
            action_filter=lambda _game, _state, _player, _legal: [99],
        )

        with pytest.raises(ValueError, match="action_filter returned illegal"):
            agent.select_action(game, state)

    def test_forced_action_precedes_action_filter(self):
        game = FourInARowGame()
        state = game.initial_state()
        for col in [0, 6, 1, 6, 2, 5]:
            state.apply_move(col)
        agent = InformationSetPUCTAgent(
            iterations=20,
            seed=1,
            action_filter=lambda _game, _state, _player, legal: [legal[0]],
        )

        action = agent.select_action(game, state)
        stats = agent.last_search_stats()

        assert action == 3
        assert stats is not None
        assert stats.extra["forced_action"] is True
        assert stats.extra["selector_mode"] == "forced_action"


def test_mcts_reports_profile_stats():
    game = FourInARowGame()
    state = game.initial_state()
    agent = MCTSAgent(iterations=4, max_rollout_depth=8, seed=1)
    action = agent.select_action(game, state)
    assert action in game.legal_actions(state)

    stats = agent.last_search_stats()
    assert stats is not None
    assert stats.extra["algo"] == "mcts"
    assert stats.extra["selector_mode"] == "mcts"
    assert stats.extra["forced_action"] is False
    assert stats.extra["single_legal_action"] is False
    assert "rollout_avg_depth" in stats.extra
    assert "terminal_rollout_rate" in stats.extra
    assert "truncation_rate" in stats.extra
    assert "root_legal_coverage" in stats.extra


def test_mcts_progressive_widening_variant_is_legal():
    game = SchottenTottenGame(seed=42)
    state = game.initial_state()
    agent = MCTSAgent(
        iterations=4,
        max_rollout_depth=8,
        progressive_widening=True,
        chance_outcome_mode="exact",
        seed=1,
    )
    action = agent.select_action(game, state)
    assert action in game.legal_actions(state)

    stats = agent.last_search_stats()
    assert stats is not None
    assert stats.extra["progressive_widening"] is True
    assert stats.extra["chance_outcome_mode"] == "exact"


def test_tactical_guarded_rl_metadata_labels_guard_and_inner_policy():
    game = FourInARowGame()
    state = game.initial_state()
    inner = RLAgent(policy_fn=lambda g, s: g.legal_actions(s)[0])
    agent = TacticalGuardedRLAgent(inner)

    action = agent.select_action(game, state)
    assert action in game.legal_actions(state)
    stats = agent.last_search_stats()
    assert stats is not None
    assert stats.extra["algo"] == "rl_tactical_guarded"
    assert stats.extra["selector_mode"] == "inner_rl"
    assert stats.extra["forced_action"] is False

    forced_state = game.initial_state()
    for col in [0, 6, 1, 6, 2, 5]:
        forced_state.apply_move(col)
    assert agent.select_action(game, forced_state) == 3
    stats = agent.last_search_stats()
    assert stats is not None
    assert stats.extra["selector_mode"] == "forced_action_guard"
    assert stats.extra["forced_action"] is True


def test_framework_agent_keys_come_from_model_catalog():
    from agents.defaults import VALID_AGENT_KEYS

    assert model_keys(category="framework") == VALID_AGENT_KEYS
    assert set(VALID_AGENT_KEYS) <= set(MODEL_CATALOG)
    assert set(MODEL_CATALOG) == {"human", *VALID_AGENT_KEYS}
    assert MODEL_CATALOG["mcts_trunc_8_fast"].optimized is True
    assert MODEL_CATALOG["is_puct_fast"].optimized is True
