import json
from unittest.mock import patch

import pytest

from engine.errors import MaxTurnsExceeded
from strategy.runner import StrategyRunner
from strategy.service import StrategyCatalog
from strategy.types import StrategyExperimentSpec


def runner(path, **kwargs):
    spec = StrategyExperimentSpec(
        "four_in_a_row", (2,), ("random",), games_per_configuration=1, interventions=False, **kwargs
    )
    return StrategyRunner(spec, output_dir=path, run_id="run")


def test_complete_manifest_required(tmp_path):
    r = runner(tmp_path)
    r.run()
    c = StrategyCatalog(tmp_path)
    assert c.verify_run("run")["verified"]
    ip = r.run_dir / "integrity.json"
    manifest = json.loads(ip.read_text())
    for name in manifest["files"]:
        bad = json.loads(json.dumps(manifest))
        del bad["files"][name]
        ip.write_text(json.dumps(bad))
        assert not c.verify_run("run")["verified"]
    ap = r.run_dir / "analysis.json"
    data = json.loads(ap.read_text())
    data["recommendations"] = ["SENTINEL"]
    ap.write_text(json.dumps(data))
    assert not c.get_run("run")["recommendations"]


@pytest.mark.slow
def test_cutoff_stays_incomplete(tmp_path):
    r = runner(tmp_path, max_turns=1)
    with pytest.raises(MaxTurnsExceeded):
        r.run()
    for _ in range(2):
        with pytest.raises(ValueError, match="unclean"):
            r.run(resume=True)
        assert not StrategyCatalog(tmp_path).verify_run("run")["verified"]


@pytest.mark.slow
def test_export_recovery_preserves_database(tmp_path):
    r = runner(tmp_path)
    with patch("strategy.publication.write_run_artifacts", side_effect=OSError):
        with pytest.raises(OSError):
            r.run()
    before = r.store_path.read_bytes()
    r.run(resume=True)
    assert StrategyCatalog(tmp_path).verify_run("run")["verified"]
    assert before == r.store_path.read_bytes()
    with pytest.raises(ValueError, match="immutable"):
        r.run(resume=True)


@pytest.mark.slow
@pytest.mark.parametrize(
    "filename", [".publishing", "analysis.json", "summary.md", "integrity.json"]
)
def test_crash_after_each_export(filename, tmp_path, monkeypatch):
    from strategy import publication as module

    r = runner(tmp_path)
    write = module._atomic_export

    def crash(path, text):
        write(path, text)
        if path.name == filename:
            raise OSError("interrupted")

    monkeypatch.setattr(module, "_atomic_export", crash)
    with pytest.raises(OSError, match="interrupted"):
        r.run()
    before = r.store_path.read_bytes()
    monkeypatch.setattr(module, "_atomic_export", write)
    if filename != "integrity.json":
        r.run(resume=True)
    assert StrategyCatalog(tmp_path).verify_run("run")["verified"]
    assert before == r.store_path.read_bytes()
    with pytest.raises(ValueError, match="immutable"):
        r.run(resume=True)


@pytest.mark.parametrize("role", ["holdout", "intervention"])
def test_finalization_verifies_recorded_partition_and_treatment_role(tmp_path, role):
    from strategy.analysis import _validate_collection
    from strategy.store import StrategyStore

    r = runner(tmp_path)
    r.run()
    with StrategyStore(r.store_path) as store:
        _validate_collection(store)
        store.connection.execute(f"UPDATE matches SET {role}=1-{role}")
        with pytest.raises(ValueError, match="schedule"):
            _validate_collection(store)


def test_wal_snapshot_survives_reader_and_detects_live_edits(tmp_path):
    import sqlite3

    r = runner(tmp_path)
    catalog = StrategyCatalog(tmp_path)
    readers = []
    play = r._run_one

    def hold(*args, **kwargs):
        db = sqlite3.connect(r.store_path)
        db.execute("BEGIN")
        db.execute("SELECT COUNT(*) FROM matches").fetchone()
        readers.append(db)
        play(*args, **kwargs)

    try:
        with patch.object(r, "_run_one", hold):
            r.run()
        assert catalog.verify_run("run")["verified"]
    finally:
        for reader in readers:
            reader.close()
    assert catalog.verify_run("run")["verified"]
    db = sqlite3.connect(r.store_path)
    try:
        db.execute("UPDATE decisions SET action_family='other'")
        db.commit()
        assert not catalog.verify_run("run")["verified"]
    finally:
        db.close()


@pytest.mark.slow
def test_crash_before_snapshot_write(tmp_path):
    r = runner(tmp_path)
    with patch("strategy.publication._atomic_export", side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            r.run()
    with patch.object(r, "_run_one", side_effect=AssertionError("unexpected rerun")):
        r.run(resume=True)
    assert StrategyCatalog(tmp_path).verify_run("run")["verified"]


def test_unverified_store_has_no_nested_confirmation(tmp_path):
    from strategy.store import StrategyStore

    r = runner(tmp_path, seed=143, holdout_fraction=0)
    r.run()
    with StrategyStore(r.store_path) as store:
        claim = json.loads(store.rows("SELECT claim_json FROM claims")[0]["claim_json"])
        claim["status"] = "robust"
        store.connection.execute("UPDATE claims SET claim_json=?", (json.dumps(claim),))
        store.connection.commit()
    data = StrategyCatalog(tmp_path).get_run("run")
    assert not data["integrity"]["verified"] and not data["recommendations"]
    summary = data["executive_summary"]
    assert summary["readiness"] == "exploratory"
    assert summary["initiative_findings"][0]["status"] == "exploratory"


@pytest.mark.slow
@pytest.mark.parametrize(
    "damage", ["missing", "corrupt", "wrong_parent", "digest", "omitted_plan", "valid"]
)
def test_shards_must_match_parent_and_verified_snapshot(tmp_path, damage):
    from dataclasses import replace

    from strategy.sharding import _spec_hash, merge_strategy_shards, plan_parallel_shards
    from strategy.store import StrategyStore

    spec = StrategyExperimentSpec(
        "four_in_a_row", (2,), ("random",), games_per_configuration=4, interventions=False
    )
    plan = plan_parallel_shards(spec, run_id="parent", total_games=4, shards_per_player_count=2)
    paths = []
    records = []
    for shard in plan:
        r = StrategyRunner(shard.spec, output_dir=tmp_path, run_id=shard.shard_id)
        r.run()
        paths.append(r.store_path)
        digest = json.loads((r.run_dir / "integrity.json").read_text())["run_sqlite_sha256"]
        records.append(
            dict(
                run_id=r.run_id,
                matches=shard.expected_matches,
                database_sha256=digest,
                spec_sha256=_spec_hash(shard.spec),
            )
        )
    if damage == "missing":
        paths.pop()
    elif damage == "corrupt":
        with StrategyStore(paths[0]) as store:
            store.connection.execute("UPDATE decisions SET action_family='fabricated'")
            store.connection.commit()
    elif damage == "digest":
        records[0]["database_sha256"] = "0" * 64
    elif damage == "omitted_plan":
        paths.pop()
        records = []
    parent = replace(
        spec,
        metadata=dict(
            sampling_plan="parallel_merged_campaign",
            requested_total_games=4,
            actual_total_games=4,
            shards=records,
        ),
    )
    if damage == "valid":
        result = merge_strategy_shards(
            parent, paths, destination=tmp_path / "parent", run_id="parent"
        )
        assert result["summary"]["matches"] == 4
        assert StrategyCatalog(tmp_path).verify_run("parent")["verified"]
        return
    with pytest.raises(ValueError):
        merge_strategy_shards(
            parent,
            paths,
            destination=tmp_path / "merged",
            run_id="other" if damage == "wrong_parent" else "parent",
        )
    assert not (tmp_path / "merged" / "integrity.json").exists()


@pytest.mark.slow
@pytest.mark.parametrize(
    "change",
    [
        """UPDATE aggregates SET payload_json='["fabricated"]' WHERE section='recommendations'""",
        "UPDATE decisions SET action_family='fabricated'",
        "DELETE FROM claims",
    ],
)
def test_first_write_recovery_requires_unchanged_finalization(tmp_path, change):
    from strategy.store import StrategyStore

    r = runner(tmp_path, seed=143, holdout_fraction=0)
    with patch("strategy.publication._atomic_export", side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            r.run()
    with StrategyStore(r.store_path) as store, store.connection:
        assert store.connection.execute(change).rowcount > 0
    with pytest.raises(ValueError, match="snapshot"):
        r.run(resume=True)
    assert not (r.run_dir / "integrity.json").exists()
