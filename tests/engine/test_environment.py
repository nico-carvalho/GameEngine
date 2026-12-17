"""Tests for the core engine interfaces and environment."""

import pytest

from agents.random_agent import RandomAgent
from engine.environment import Environment, MatchResult


class _RecordingRandomAgent(RandomAgent):
    def __init__(self, seed):
        super().__init__(seed=seed)
        self.notifications = []

    def notify_result(self, game, state, reward):
        self.notifications.append((game.is_terminal(state), reward))


class TestEnvironment:
    def test_clean_terminal_match_notifies_every_agent(self):
        from games.four_in_a_row.game import FourInARowGame

        agents = [_RecordingRandomAgent(1), _RecordingRandomAgent(2)]
        Environment(FourInARowGame(), agents, max_turns=100).run()

        assert [len(agent.notifications) for agent in agents] == [1, 1]
        assert all(agent.notifications[0][0] for agent in agents)

    def test_schotten_totten_random_game(self):
        from games.schotten_totten.game import SchottenTottenGame

        game = SchottenTottenGame(seed=42)
        agents = [RandomAgent(seed=1), RandomAgent(seed=2)]
        env = Environment(game, agents, max_turns=5000)
        result = env.run()
        assert result.game_name == "Schotten Totten"
        assert result.num_turns > 0
        assert 0 in result.rewards
        assert 1 in result.rewards

    def test_kingdomino_random_game(self):
        from games.kingdomino.game import KingdominoGame

        game = KingdominoGame(num_players=2, seed=42)
        agents = [RandomAgent(seed=1), RandomAgent(seed=2)]
        env = Environment(game, agents, max_turns=5000)
        result = env.run()
        assert result.game_name == "Kingdomino"
        assert result.num_turns > 0

    def test_kingdomino_3_players(self):
        from games.kingdomino.game import KingdominoGame

        game = KingdominoGame(num_players=3, seed=42)
        agents = [RandomAgent(seed=i) for i in range(3)]
        env = Environment(game, agents, max_turns=5000)
        result = env.run()
        assert result.num_turns > 0

    def test_wrong_agent_count_raises(self):
        from games.schotten_totten.game import SchottenTottenGame

        game = SchottenTottenGame()
        with pytest.raises(ValueError):
            Environment(game, [RandomAgent()])

    def test_match_result_winner(self):
        r = MatchResult("test", {0: 1.0, 1: 0.0}, 10)
        assert r.winner == 0

    def test_match_result_draw(self):
        r = MatchResult("test", {0: 0.5, 1: 0.5}, 10)
        assert r.winner is None
