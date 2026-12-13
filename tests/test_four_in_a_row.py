"""Unit tests for the 4-in-a-row game implementation."""

from __future__ import annotations

import pytest

from agents.heuristic_agent import HeuristicAgent
from engine.game import GameType
from games.four_in_a_row.game import FourInARowGame


def _play(state, moves):
    undos = []
    for col in moves:
        undos.append(state.apply_move(col))
    return undos


class TestRules:
    def test_initial_state(self):
        game = FourInARowGame()
        state = game.initial_state()
        assert state.rows == 6
        assert state.cols == 7
        assert state.connect == 4
        assert state.current == 0
        assert game.legal_actions(state) == list(range(7))

    def test_game_type_is_perfect_info_deterministic_zero_sum(self):
        game = FourInARowGame()
        assert GameType.SEQUENTIAL in game.game_type
        assert GameType.PERFECT_INFORMATION in game.game_type
        assert GameType.DETERMINISTIC in game.game_type
        assert GameType.ZERO_SUM in game.game_type
        assert GameType.STOCHASTIC not in game.game_type

    def test_discs_fall_to_lowest_empty_row(self):
        state = FourInARowGame().initial_state()
        state.apply_move(3)
        state.apply_move(3)
        assert state.grid[5][3] == 1
        assert state.grid[4][3] == 2
        assert state.drop_row(3) == 3
        assert state.is_playable_empty(3, 3)

    def test_full_column_is_illegal(self):
        state = FourInARowGame().initial_state()
        _play(state, [0, 0, 0, 0, 0, 0])
        assert 0 not in state.legal_moves()
        with pytest.raises(ValueError):
            state.apply_move(0)


class TestWinDetection:
    def test_horizontal_win(self):
        game = FourInARowGame()
        state = game.initial_state()
        _play(state, [0, 6, 1, 6, 2, 5, 3])
        assert game.is_terminal(state)
        assert state.winner == 0
        assert game.rewards(state) == {0: 1.0, 1: 0.0}

    def test_vertical_win(self):
        state = FourInARowGame().initial_state()
        _play(state, [0, 1, 0, 1, 0, 1, 0])
        assert state.is_over
        assert state.winner == 0

    def test_diagonal_win(self):
        state = FourInARowGame().initial_state()
        _play(state, [0, 1, 1, 2, 6, 2, 2, 3, 5, 3, 5, 3, 3])
        assert state.is_over
        assert state.winner == 0


class TestEncodingAndObservation:
    def test_action_encoding_roundtrip_and_mask(self):
        game = FourInARowGame()
        state = game.initial_state()
        for action in game.legal_actions(state):
            action_int = game.action_to_int(state, action)
            assert action_int == action
            assert game.int_to_action(state, action_int) == action
        assert game.legal_actions_mask(state) == [1, 1, 1, 1, 1, 1, 1]

    def test_int_to_action_rejects_full_column(self):
        game = FourInARowGame()
        state = game.initial_state()
        _play(state, [0, 0, 0, 0, 0, 0])
        assert game.int_to_action(state, 0) is None

    def test_observation_tensor_is_relative_to_player(self):
        game = FourInARowGame()
        state = game.initial_state()
        state.apply_move(3)
        p0 = game.observation_tensor(state, 0)
        p1 = game.observation_tensor(state, 1)
        assert len(p0) == len(p1)
        assert p0 != p1

    def test_parse_action_accepts_column_aliases(self):
        game = FourInARowGame()
        state = game.initial_state()
        assert game.parse_action(state, "3") == 3
        assert game.parse_action(state, "col 4") == 4
        assert game.parse_action(state, "column 5") == 5
        assert game.parse_action(state, "drop 6") == 6


class TestHeuristicAndSearchHooks:
    def test_terminal_heuristic(self):
        game = FourInARowGame()
        state = game.initial_state()
        _play(state, [0, 6, 1, 6, 2, 5, 3])
        assert game.heuristic(state, 0) == 1.0
        assert game.heuristic(state, 1) == -1.0

    def test_open_three_scores_positive_for_owner(self):
        game = FourInARowGame()
        state = game.initial_state()
        _play(state, [0, 6, 1, 6, 2])
        assert game.heuristic(state, 0) > game.heuristic(state, 1)

    def test_move_ordering_takes_immediate_win_first(self):
        game = FourInARowGame()
        state = game.initial_state()
        _play(state, [0, 6, 1, 6, 2, 5])
        ordered = game.move_ordering(game, state, game.legal_actions(state))
        assert ordered[0] == 3

    def test_policy_priors_prioritize_immediate_win(self):
        game = FourInARowGame()
        state = game.initial_state()
        _play(state, [0, 6, 1, 6, 2, 5])
        priors = game.policy_priors(state, 0, game.legal_actions(state))
        assert max(priors, key=priors.get) == 3
        assert sum(priors.values()) == pytest.approx(1.0)

    def test_policy_priors_prioritize_immediate_block(self):
        game = FourInARowGame()
        state = game.initial_state()
        _play(state, [6, 0, 6, 1, 5, 2])
        priors = game.policy_priors(state, 0, game.legal_actions(state))
        assert max(priors, key=priors.get) == 3

    def test_forced_action_takes_immediate_win(self):
        game = FourInARowGame()
        state = game.initial_state()
        _play(state, [0, 6, 1, 6, 2, 5])
        assert game.forced_action(state, 0, game.legal_actions(state)) == 3

    def test_forced_action_blocks_single_immediate_loss(self):
        game = FourInARowGame()
        state = game.initial_state()
        _play(state, [6, 0, 6, 1, 5, 2])
        assert game.forced_action(state, 0, game.legal_actions(state)) == 3

    def test_recommended_alphabeta_depth(self):
        assert FourInARowGame().recommended_alphabeta_depth() == 5

    def test_heuristic_agent_takes_immediate_win(self):
        game = FourInARowGame()
        state = game.initial_state()
        _play(state, [0, 6, 1, 6, 2, 5])
        assert HeuristicAgent().select_action(game, state) == 3

    def test_state_key_changes_after_move(self):
        game = FourInARowGame()
        state = game.initial_state()
        before = game.state_key(state)
        state.apply_move(3)
        assert game.state_key(state) != before

    def test_state_key_canonicalizes_horizontal_reflection(self):
        game = FourInARowGame()
        left = game.initial_state()
        right = game.initial_state()
        _play(left, [0, 1, 0, 2, 3])
        _play(right, [6, 5, 6, 4, 3])

        assert game.state_key(left) == game.state_key(right)
        assert game.tree_reuse_key(left) != game.tree_reuse_key(right)
        assert game.transposition_action_to_canonical(
            left, 0
        ) == game.transposition_action_to_canonical(right, 6)

    def test_incremental_bitboards_restore_after_undo(self):
        game = FourInARowGame()
        state = game.initial_state()
        before = (state.player_mask(0), state.player_mask(1), list(state._heights))
        undo = state.apply_move(3)
        state.undo_move(undo)

        assert (state.player_mask(0), state.player_mask(1), state._heights) == before

    def test_information_state_key_uses_compact_perfect_info_key(self):
        game = FourInARowGame()
        state = game.initial_state()
        _play(state, [3, 2, 3])

        key = game.information_state_key(state, 0)

        assert key == game.tree_reuse_key(state)
        assert isinstance(key, tuple)
        assert key[:3] == (state.rows, state.cols, state.connect)
        assert key[3:] == game.state_key(state)
        mirrored = game.initial_state()
        _play(mirrored, [3, 4, 3])
        assert game.state_key(mirrored) == game.state_key(state)
        assert game.information_state_key(mirrored, 0) != key
        assert all(not isinstance(part, list) for part in key)

    def test_search_leaf_rewards_are_zero_sum(self):
        game = FourInARowGame()
        state = game.initial_state()
        _play(state, [3, 2, 3])

        rewards = game.search_leaf_rewards(state)

        assert set(rewards) == {0, 1}
        assert rewards[0] + rewards[1] == pytest.approx(1.0)
