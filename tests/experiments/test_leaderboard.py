import shutil
import tempfile

import pytest

from engine.environment import MatchResult
from experiments.leaderboard import EloLeaderboard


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

    @pytest.mark.parametrize("internal", [True, False])
    def test_capped_match_counts_as_attempt_only(self, internal):
        from experiments.tournament import TournamentResult

        match = self._make_match(0)
        if internal:
            match.terminal_reason = "max_turns_exceeded"
        else:
            match.terminated_cleanly = False
            match.abort_reason = "MaxTurnsExceeded"
        summary = TournamentResult("odin", ["AgentA", "AgentB"])
        summary.record(match)
        self.lb.update_from_match("odin", match)
        assert not self.lb.get_ratings("odin")
        assert summary.games_played == {"AgentA": 1, "AgentB": 1}
        assert not summary.wins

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
