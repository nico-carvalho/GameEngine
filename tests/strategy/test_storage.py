from __future__ import annotations

import json
from pathlib import Path

from strategy.runner import StrategyRunner, _source_fingerprint
from strategy.service import StrategyCatalog
from strategy.types import StrategyExperimentSpec
from tests.support.strategy import _new_store


def test_source_fingerprint_is_independent_of_current_directory(tmp_path: Path, monkeypatch):
    expected = _source_fingerprint("four_in_a_row")
    monkeypatch.chdir(tmp_path)
    assert _source_fingerprint("four_in_a_row") == expected


def test_integrity_manifest_rejects_paths_outside_artifact(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=1,
        interventions=False,
    )
    StrategyRunner(spec, output_dir=tmp_path, run_id="unsafe-integrity").run()
    integrity_path = tmp_path / "unsafe-integrity" / "integrity.json"
    integrity_path.write_text(json.dumps({"files": {"../outside": "not-a-hash"}}), encoding="utf-8")
    report = StrategyCatalog(tmp_path).get_run("unsafe-integrity")["integrity"]
    assert report["verified"] is False
    assert report["files"]["../outside"]["reason"] == "unsupported integrity path"


def test_legacy_store_migration_adds_strategy_observation_columns(tmp_path: Path):
    spec = StrategyExperimentSpec("four_in_a_row", (2,), ("random",))
    path = tmp_path / "legacy.sqlite"
    with _new_store(path, spec) as store:
        store.connection.execute("ALTER TABLE matches DROP COLUMN profile")
        store.connection.execute("ALTER TABLE matches DROP COLUMN treatment_action_json")
        store.connection.execute("ALTER TABLE matches DROP COLUMN treatment_actions_json")
        store.connection.execute("ALTER TABLE decisions DROP COLUMN legal_actions_json")
        store.connection.execute("ALTER TABLE decisions DROP COLUMN post_state_features_json")
        store.connection.execute("UPDATE run SET schema_version=1")
        store.connection.commit()
        assert store.migrate() == (1, 6)
        match_columns = {row[1] for row in store.connection.execute("PRAGMA table_info(matches)")}
        decision_columns = {
            row[1] for row in store.connection.execute("PRAGMA table_info(decisions)")
        }
        assert {
            "profile",
            "state_metrics_json",
            "treatment_action_json",
            "treatment_actions_json",
        }.issubset(match_columns)
        assert {"legal_actions_json", "post_state_features_json"}.issubset(decision_columns)
        assert store.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='aggregates'"
        ).fetchone()
