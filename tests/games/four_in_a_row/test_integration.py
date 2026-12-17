"""Deep / stress tests for 4 in a Row.

Exercises undo correctness, random-game termination, agent integration,
and framework behaviour on a deterministic perfect-information game.
"""

from __future__ import annotations

import random as rng

import pytest

from games.four_in_a_row.game import FourInARowGame
from games.four_in_a_row.state import FourInARowState


def _snapshot(state: FourInARowState):
    return (
        tuple(tuple(row) for row in state.grid),
        state.current,
        state.winner,
        state.is_draw,
        state.is_over,
    )


class TestUndoFuzz:
    def _fuzz_undo(self, seed: int, steps: int):
        state = FourInARowState.new_game()
        original = _snapshot(state)
        random = rng.Random(seed)
        undos = []

        for _ in range(steps):
            if state.is_over:
                break
            actions = state.legal_moves()
            if not actions:
                break
            undos.append(state.apply_move(random.choice(actions)))

        while undos:
            state.undo_move(undos.pop())

        assert _snapshot(state) == original

    @pytest.mark.parametrize("seed", range(20))
    def test_fuzz_undo_parametric(self, seed):
        self._fuzz_undo(seed=seed, steps=42)


class TestGameCompletion:
    def test_random_games_terminate(self):
        for seed in range(10):
            game = FourInARowGame(seed=seed)
            state = game.initial_state()
            random = rng.Random(seed)
            for _ in range(game.max_game_length):
                if game.is_terminal(state):
                    break
                actions = game.legal_actions(state)
                assert actions
                game.apply_action(state, random.choice(actions))
            assert game.is_terminal(state)
            rewards = game.rewards(state)
            assert set(rewards) == {0, 1}
            assert all(0.0 <= r <= 1.0 for r in rewards.values())

    def test_environment_random_vs_random(self):
        from agents.random_agent import RandomAgent
        from engine.environment import Environment

        game = FourInARowGame()
        env = Environment(
            game,
            [RandomAgent(seed=1), RandomAgent(seed=2)],
            max_turns=game.max_game_length,
        )
        result = env.run()
        assert result.game_name == "4 in a Row"
        assert result.num_turns > 0
        assert result.terminated_cleanly is True

    def test_environment_is_deterministic_with_agent_seeds(self):
        from agents.random_agent import RandomAgent
        from engine.environment import Environment

        results = []
        for _ in range(2):
            game = FourInARowGame()
            env = Environment(
                game,
                [RandomAgent(seed=10), RandomAgent(seed=20)],
                max_turns=game.max_game_length,
                strict_reproducible=True,
            )
            results.append(env.run())
        assert results[0].rewards == results[1].rewards
        assert [m.action for m in results[0].moves] == [m.action for m in results[1].moves]


class TestAgentIntegration:
    def _check_agent(self, agent):
        game = FourInARowGame()
        state = game.initial_state()
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state), (
            f"{agent.label} produced illegal action {action}"
        )

    def test_random(self):
        from agents.random_agent import RandomAgent

        self._check_agent(RandomAgent(seed=1))

    def test_heuristic(self):
        from agents.heuristic_agent import HeuristicAgent

        self._check_agent(HeuristicAgent())

    def test_alphabeta(self):
        from agents.tree_search_agent import AlphaBetaAgent

        self._check_agent(AlphaBetaAgent(depth=4))

    def test_mcts(self):
        from agents.mcts_agent import MCTSAgent

        self._check_agent(MCTSAgent(iterations=30, seed=1, reuse_tree=True))


class TestSearchTactics:
    def test_alphabeta_finds_forced_one_move_win(self):
        from agents.tree_search_agent import AlphaBetaAgent

        game = FourInARowGame()
        state = game.initial_state()
        for col in [0, 6, 1, 6, 2, 5]:
            game.apply_action(state, col)

        assert AlphaBetaAgent(depth=2).select_action(game, state) == 3

    def test_heuristic_blocks_immediate_loss(self):
        from agents.heuristic_agent import HeuristicAgent

        game = FourInARowGame()
        state = game.initial_state()
        for col in [6, 0, 5, 1, 6, 2]:
            game.apply_action(state, col)

        assert state.current == 0
        assert HeuristicAgent().select_action(game, state) == 3
