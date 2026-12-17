"""Preserve the reviewed game and model contracts independently of timing."""

import json
import re

import pytest

from agents.profiles import GA_OPPONENT, LEGACY_BATCH, AgentProfile
from games.registry import get_game_keys
from tests.support.paths import FIXTURES, ROOT
from tools import optimization_probe as probe
from tools.optimization_probe import snapshot

REFERENCE = json.loads((FIXTURES / "optimizations-11ff0c4.json").read_text())


@pytest.mark.slow
@pytest.mark.parametrize("game_key", sorted(set(REFERENCE) | set(get_game_keys())))
def test_optimization_contract(game_key, monkeypatch, tmp_path):
    # Local experiments may have promoted a different set of weights.
    monkeypatch.chdir(tmp_path)
    # Replay the historical non-GUI policies against the unmodified hashes.
    # Current defaults are checked directly against live GUI sessions in test_play_profiles.
    monkeypatch.setattr(
        probe,
        "ALL_PROFILES",
        {
            "interactive": AgentProfile("legacy_interactive", 500, 20),
            "tournament": LEGACY_BATCH,
            "ga_opponent": GA_OPPONENT,
        },
    )
    original = probe.settings

    def original_fields(*args, **kwargs):
        record = original(*args, **kwargs)
        record["game_identity"].pop("board_rules", None)
        return record

    monkeypatch.setattr(probe, "settings", original_fields)
    assert snapshot(game_key) == REFERENCE[game_key]


def test_agent_guide_paths_exist():
    guide = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    paths = re.findall(r"\]\(([^)#]+)\)", guide)
    assert paths
    assert not [path for path in paths if not (ROOT / path).exists()]
