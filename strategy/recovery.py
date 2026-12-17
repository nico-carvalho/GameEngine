"""Verify a pending publication before replaying its final export."""

from __future__ import annotations

import json
from typing import Any

from strategy.publication import publish_run, write_run_artifacts
from strategy.store import StrategyStore


def recover_publication(store: StrategyStore, run: dict[str, Any]) -> dict[str, Any]:
    from strategy.queries import validate_collection
    from strategy.replay import replay_match

    path = store.path
    marker = path.parent / ".publishing"
    if run["status"] == "complete" and (
        not marker.exists() or marker.read_text() != store.snapshot_hash()
    ):
        raise ValueError("immutable database lacks matching publication snapshot")
    manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
    if any(manifest[key] != run[key] for key in ("run_id", "spec", "provenance")):
        raise ValueError("publication manifest differs from frozen database")
    validate_collection(store)
    for row in store.rows("SELECT match_id FROM matches"):
        if not replay_match(store, row["match_id"]).verified:
            raise ValueError("publication replay failed")
    analysis = {
        row["section"]: json.loads(row["payload_json"])
        for row in store.rows("SELECT * FROM aggregates WHERE section != '_pending_sha256'")
    }
    if not analysis.get("finalization", {}).get("complete"):
        raise ValueError("missing finalized aggregates")
    if run["status"] == "publishing":
        publish_run(store, analysis, run["run_id"])
    else:
        analysis["run"] = run
        write_run_artifacts(path, analysis, run["run_id"])
    return analysis
