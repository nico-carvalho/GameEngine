import shutil
import tempfile

from experiments.logger import ExperimentLogger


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
