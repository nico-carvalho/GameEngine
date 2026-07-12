"""Unit tests for infrastructure: config registry, experiment logger, leaderboard."""

import shutil
import tempfile

import pytest

from engine.config_registry import ConfigEntry, ConfigRegistry
from engine.environment import MatchResult
from experiments.leaderboard import EloLeaderboard
from experiments.logger import ExperimentLogger


class TestConfigRegistry:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.registry = ConfigRegistry(base_dir=self.tmpdir)

    def teardown_method(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_save_and_load(self):
        params = {"weight_a": 0.5, "weight_b": 0.3}
        entry = self.registry.save("odin", "heuristic", params)
        assert entry.version == 1
        assert entry.game == "odin"

        loaded = self.registry.load("odin", "heuristic")
        assert loaded.params == params
        assert loaded.version == 1

    def test_auto_increment_version(self):
        self.registry.save("odin", "heuristic", {"a": 1.0})
        self.registry.save("odin", "heuristic", {"a": 2.0})
        entry3 = self.registry.save("odin", "heuristic", {"a": 3.0})
        assert entry3.version == 3

    def test_load_specific_version(self):
        self.registry.save("odin", "heuristic", {"a": 1.0})
        self.registry.save("odin", "heuristic", {"a": 2.0})

        v1 = self.registry.load("odin", "heuristic", version=1)
        assert v1.params["a"] == 1.0

        v2 = self.registry.load("odin", "heuristic", version=2)
        assert v2.params["a"] == 2.0

    def test_list_versions(self):
        self.registry.save("odin", "heuristic", {"a": 1.0})
        self.registry.save("odin", "heuristic", {"a": 2.0})

        versions = self.registry.list_versions("odin", "heuristic")
        assert len(versions) == 2
        assert versions[0].version == 2  # newest first

    def test_list_games_and_agents(self):
        self.registry.save("odin", "heuristic", {"a": 1.0})
        self.registry.save("schotten_totten", "mcts", {"b": 2.0})

        games = self.registry.list_games()
        assert "odin" in games
        assert "schotten_totten" in games

        agents = self.registry.list_agents("odin")
        assert "heuristic" in agents

    def test_summary(self):
        self.registry.save("odin", "heuristic", {"a": 1.0}, metadata={"fitness": 0.85})
        summary = self.registry.summary()
        assert "odin" in summary
        assert "heuristic" in summary

    def test_load_nonexistent_raises(self):
        with pytest.raises(FileNotFoundError):
            self.registry.load("nonexistent", "agent")

    def test_config_entry_serialization(self):
        entry = ConfigEntry("odin", "heuristic", 1, {"a": 0.5}, {"fitness": 0.9})
        d = entry.to_dict()
        loaded = ConfigEntry.from_dict(d)
        assert loaded.params == entry.params
        assert loaded.metadata == entry.metadata


class TestExperimentLogger:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.logger = ExperimentLogger(log_dir=self.tmpdir)

    def teardown_method(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_log_and_load(self):
        self.logger.log("tournament", "odin", {"agents": ["a", "b"]}, {"wins": {"a": 5}})
        records = self.logger.load_all()
        assert len(records) == 1
        assert records[0].game == "odin"

    def test_multiple_logs(self):
        self.logger.log("tournament", "odin", {}, {"w": 1})
        self.logger.log("tuning", "odin", {}, {"f": 0.5})
        self.logger.log("tournament", "schotten_totten", {}, {"w": 2})

        all_records = self.logger.load_all()
        assert len(all_records) == 3

        odin_records = self.logger.load_by_game("odin")
        assert len(odin_records) == 2

        tuning_records = self.logger.load_by_type("tuning")
        assert len(tuning_records) == 1

    def test_log_tournament_convenience(self):
        record = self.logger.log_tournament(
            game="odin",
            agents=["MCTS", "Random"],
            games_per_matchup=10,
            win_rates={"MCTS": 0.8, "Random": 0.2},
        )
        assert record.experiment_type == "tournament"
        assert record.results["win_rates"]["MCTS"] == 0.8

    def test_log_tuning_convenience(self):
        record = self.logger.log_tuning(
            game="odin",
            agent_type="heuristic",
            generations=20,
            population_size=10,
            best_config={"a": 0.5},
            best_fitness=0.95,
        )
        assert record.results["best_fitness"] == 0.95

    def test_summary(self):
        self.logger.log("tournament", "odin", {}, {"win_rates": {"A": 0.6}})
        summary = self.logger.summary()
        assert "tournament" in summary
        assert "odin" in summary


class TestEloLeaderboard:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.lb = EloLeaderboard(log_dir=self.tmpdir)

    def teardown_method(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _make_match(self, winner: int) -> MatchResult:
        rewards = {0: 1.0, 1: 0.0} if winner == 0 else {0: 0.0, 1: 1.0}
        return MatchResult(
            game_name="odin",
            rewards=rewards,
            num_turns=10,
            agent_labels={0: "AgentA", 1: "AgentB"},
        )

    def test_update_from_match(self):
        match = self._make_match(winner=0)
        self.lb.update_from_match("odin", match)
        self.lb.save()

        ratings = self.lb.get_ratings("odin")
        assert ratings["AgentA"].elo > 1500
        assert ratings["AgentB"].elo < 1500

    def test_update_from_matches(self):
        matches = [self._make_match(0) for _ in range(5)]
        self.lb.update_from_matches("odin", matches)

        ranking = self.lb.get_ranking("odin")
        assert ranking[0][0] == "AgentA"
        assert ranking[0][1].wins == 5

    def test_persistence(self):
        self.lb.update_from_matches("odin", [self._make_match(0)])

        lb2 = EloLeaderboard(log_dir=self.tmpdir)
        rating = lb2.get_rating("odin", "AgentA")
        assert rating is not None
        assert rating.elo > 1500

    def test_display(self):
        self.lb.update_from_matches("odin", [self._make_match(0)])
        display = self.lb.display()
        assert "AgentA" in display
        assert "odin" in display

    def test_list_games(self):
        self.lb.update_from_matches("odin", [self._make_match(0)])
        self.lb.update_from_matches("schotten_totten", [self._make_match(1)])
        games = self.lb.list_games()
        assert "odin" in games
        assert "schotten_totten" in games

    def test_general_sum_rewards_do_not_create_elo_on_both_sides(self):
        match = MatchResult(
            game_name="kingdomino",
            rewards={0: 1.0, 1: 0.8},
            num_turns=10,
            agent_labels={0: "AgentA", 1: "AgentB"},
        )
        self.lb.update_from_match("kingdomino", match)
        ratings = self.lb.get_ratings("kingdomino")

        assert ratings["AgentA"].elo > 1500.0
        assert ratings["AgentB"].elo < 1500.0
        assert ratings["AgentA"].elo + ratings["AgentB"].elo == pytest.approx(3000.0)


def test_multiplayer_tournament_rotates_all_competitors_through_seats():
    from agents.random_agent import RandomAgent
    from experiments.tournament import Tournament
    from games.kingdomino.game import KingdominoGame

    tournament = Tournament(
        KingdominoGame(num_players=3, seed=1),
        {label: RandomAgent(seed=i) for i, label in enumerate("ABCD")},
        verbose=False,
    )
    matchups = tournament._generate_matchups(list("ABCD"), 3)

    assert len(matchups) == 24
    assert {tuple(matchup) for matchup in matchups} == set(
        __import__("itertools").permutations("ABCD", 3)
    )
