import shutil
import tempfile

import pytest

from engine.config_registry import ConfigEntry, ConfigRegistry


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
