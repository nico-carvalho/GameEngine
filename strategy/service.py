"""Read-only catalog used by the Strategy Atlas API."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from strategy.analysis import _load_matches, _summary, analyze_store
from strategy.replay import replay_match
from strategy.store import StrategyStore, discover_runs
from strategy.types import require_supported_run


def _file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _regret(rows: list[dict[str, Any]], action: Any, field: str) -> float | None:
    """Retrospective gap, requiring one visit for the choice and another action."""
    values = [row[field] for row in rows if row[field] is not None]
    chosen = next((row[field] for row in rows if row["action"] == action), None)
    return float(max(values) - chosen) if len(values) > 1 and chosen is not None else None


class StrategyCatalog:
    def __init__(self, base_dir: str | Path = "artifacts/strategy") -> None:
        self.base_dir = Path(base_dir)

    def list_runs(self) -> list[dict[str, Any]]:
        runs = []
        for path in discover_runs(self.base_dir):
            try:
                with StrategyStore(path) as store:
                    store.connection.execute("BEGIN")
                    payload = store.run_payload()
                    summary_path = path.parent / "analysis.json"
                    payload["integrity"] = self._integrity(store)
                    if payload["integrity"]["verified"] and summary_path.exists():
                        summary = json.loads(summary_path.read_text(encoding="utf-8")).get(
                            "summary", {}
                        )
                    else:
                        summary = _summary(_load_matches(store))
                    payload["summary"] = summary
                    runs.append(payload)
            except (OSError, ValueError, json.JSONDecodeError, sqlite3.DatabaseError):
                continue
        return sorted(runs, key=lambda row: row["created_at"], reverse=True)

    def get_run(
        self,
        run_id: str,
        *,
        model: str | None = None,
        profile: str | None = None,
        phase: str | None = None,
        player_count: int | None = None,
    ) -> dict[str, Any]:
        path = self._path(run_id)
        scoped = (
            model not in (None, "pooled")
            or profile not in (None, "all")
            or phase not in (None, "all")
            or player_count is not None
        )
        with StrategyStore(path) as store:
            store.connection.execute("BEGIN")
            integrity = self._integrity(store)
            run = store.run_payload()
            try:
                require_supported_run(run)
                supported = True
            except ValueError:
                supported = False
            if scoped:
                require_supported_run(run)
                payload = analyze_store(
                    store, model=model, profile=profile, phase=phase, player_count=player_count
                )
                payload["filter_scope"] = {
                    "model": model,
                    "profile": profile,
                    "phase": phase,
                    "player_count": player_count,
                }
            elif (
                supported
                and integrity["verified"]
                and (analysis_path := path.parent / "analysis.json").exists()
            ):
                payload = json.loads(analysis_path.read_text(encoding="utf-8"))
            elif supported:
                payload = analyze_store(store)
            else:
                payload = {
                    "run": run,
                    "summary": _summary(_load_matches(store)),
                    "maps": {
                        "observed": [],
                        "standardized": [],
                        "causal": [],
                        "causal_standardized": [],
                        "difference": [],
                    },
                    "claims": [],
                    "recommendations": [],
                    "initiative": [],
                    "representative_matches": [],
                    "bias": {"comparisons": []},
                    "outcome_schema": {"legacy": True},
                    "strategy_families": {"families": [], "numeric_associations": []},
                }
        payload["run"] = run
        payload["historical"] = not supported
        if not supported or run["status"] != "complete" or not integrity["verified"]:
            payload["recommendations"] = []
            if summary := payload.get("executive_summary"):
                summary["readiness"] = "exploratory"
                for section in ("initiative_findings", "opening_findings"):
                    for finding in summary[section]:
                        finding["status"] = "exploratory"
            payload["claims"] = [
                dict(claim, archived_status=claim.get("status"), status="exploratory")
                for claim in payload.get("claims", [])
            ]
        payload["integrity"] = integrity
        return payload

    def get_match(self, run_id: str, match_id: str) -> dict[str, Any]:
        path = self._path(run_id)
        with StrategyStore(path) as store:
            try:
                require_supported_run(store.run_payload())
                supported = True
            except ValueError:
                supported = False
            matches = store.rows("SELECT * FROM matches WHERE match_id=?", (match_id,))
            if not matches:
                raise KeyError(match_id)
            decisions = store.rows(
                "SELECT * FROM decisions WHERE match_id=? ORDER BY turn", (match_id,)
            )
            chance = store.rows(
                "SELECT * FROM chance_events WHERE match_id=? ORDER BY turn", (match_id,)
            )
            continuation_rows = (
                store.rows(
                    "WITH target_positions AS ("
                    "SELECT DISTINCT position_key FROM decisions WHERE match_id=?"
                    ") SELECT d.position_key,d.action_json,d.player_id,m.rewards_json,"
                    "m.profile,m.model_by_seat_json "
                    "FROM decisions d JOIN matches m ON m.match_id=d.match_id "
                    "JOIN target_positions t ON t.position_key=d.position_key "
                    "WHERE m.clean=1",
                    (match_id,),
                )
                if decisions and supported
                else []
            )
        continuations: dict[tuple[str, str], list[float]] = {}
        instrument_continuations: dict[tuple[str, str, str], list[float]] = {}
        for row in continuation_rows:
            rewards = json.loads(row["rewards_json"])
            key = (row["position_key"], row["action_json"])
            reward = float(rewards.get(str(row["player_id"]), 0.0))
            continuations.setdefault(key, []).append(reward)
            models = json.loads(row["model_by_seat_json"])
            instrument = f"{models[str(row['player_id'])]}@{row['profile']}"
            instrument_continuations.setdefault((*key, instrument), []).append(reward)
        match_models = json.loads(matches[0]["model_by_seat_json"])
        for decision in decisions:
            decision["legal_actions"] = json.loads(decision["legal_actions_json"])
            decision["post_state_features"] = json.loads(decision["post_state_features_json"])
            decision["search"] = json.loads(decision["search_json"])
            # Older PIMC captures reused the preceding search on forced moves.
            # Preserve the stored artifact, but do not display that stale PV.
            if decision["legal_count"] == 1:
                search = decision["search"]
                variation = search.get("principal_variation") or []
                chosen = json.loads(decision["action_json"])
                scores = search.get("action_scores", [])
                if (variation and variation[0] != chosen) or any(
                    score.get("action") != chosen for score in scores
                ):
                    decision["search"] = {"unavailable_reason": "stale forced-move capture"}
            instrument = f"{match_models[str(decision['player_id'])]}@{matches[0]['profile']}"
            chosen_action = json.loads(decision["action_json"])
            estimates = [
                {
                    "action": json.loads(action_json),
                    "visits": len(values),
                    "avg_reward": sum(values) / len(values),
                    "model_visits": len(
                        instrument_continuations.get((position_key, action_json, instrument), ())
                    ),
                    "model_avg_reward": (
                        sum(instrument_continuations[(position_key, action_json, instrument)])
                        / len(instrument_continuations[(position_key, action_json, instrument)])
                        if (position_key, action_json, instrument) in instrument_continuations
                        else None
                    ),
                }
                for (position_key, action_json), values in continuations.items()
                if position_key == decision["position_key"]
            ]
            decision["continuation_estimates"] = estimates

            decision["empirical_regret"] = _regret(estimates, chosen_action, "model_avg_reward")
            decision["empirical_regret_basis"] = "same_model_and_budget"
            decision["pooled_empirical_regret"] = _regret(estimates, chosen_action, "avg_reward")
        return {
            "match": matches[0],
            "decisions": decisions,
            "chance": chance,
            "historical": not supported,
        }

    def compare_runs(self, run_ids: list[str]) -> dict[str, Any]:
        """Return aligned aggregates from any number of immutable runs of one game."""
        unique_ids = list(dict.fromkeys(run_ids))
        if not unique_ids:
            raise ValueError("at least one run id is required")
        payloads = [self.get_run(run_id) for run_id in unique_ids]
        for payload in payloads:
            require_supported_run(payload["run"])
        games = {payload["run"]["spec"]["game_key"] for payload in payloads}
        if len(games) != 1:
            raise ValueError("strategy runs must target the same game")

        versions = {
            json.dumps(
                payload["run"].get("provenance", {}).get("artifact_versions"), sort_keys=True
            )
            for payload in payloads
        }
        if len(versions) > 1:
            raise ValueError("Cannot compare runs with incompatible rules or analysis versions")

        def tagged(section: str) -> list[dict[str, Any]]:
            return [
                dict(row, run_id=run_id)
                for run_id, payload in zip(unique_ids, payloads, strict=False)
                for row in payload.get(section, [])
            ]

        map_names = sorted({name for payload in payloads for name in payload.get("maps", {})})
        return {
            "game_key": games.pop(),
            "run_ids": unique_ids,
            "runs": [
                {
                    "run_id": run_id,
                    "summary": payload["summary"],
                    "spec": payload["run"]["spec"],
                    "integrity": payload.get("integrity", {}),
                    "bias_score": payload.get("bias", {}).get("score"),
                }
                for run_id, payload in zip(unique_ids, payloads, strict=False)
            ],
            "initiative": tagged("initiative"),
            "maps": {
                name: [
                    dict(row, run_id=run_id)
                    for run_id, payload in zip(unique_ids, payloads, strict=False)
                    for row in payload.get("maps", {}).get(name, [])
                ]
                for name in map_names
            },
            "claims": tagged("claims"),
        }

    def verify_run(self, run_id: str) -> dict[str, Any]:
        path = self._path(run_id)
        failures = []
        verified = 0
        with StrategyStore(path) as store:
            store.connection.execute("BEGIN")
            complete = store.run_payload()["status"] == "complete"
            match_ids = [row["match_id"] for row in store.rows("SELECT match_id FROM matches")]
            for match_id in match_ids:
                try:
                    replay = replay_match(store, match_id)
                    if replay.verified:
                        verified += 1
                    else:
                        failures.append({"match_id": match_id, "error": "result mismatch"})
                except (KeyError, ValueError) as exc:
                    failures.append({"match_id": match_id, "error": str(exc)})
            integrity = self._integrity(store)
        return {
            "run_id": run_id,
            "verified": complete and integrity["verified"] and not failures,
            "integrity": integrity,
            "replayed_matches": verified,
            "total_matches": len(match_ids),
            "failures": failures,
        }

    def _path(self, run_id: str) -> Path:
        if not run_id or any(
            char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
            for char in run_id
        ):
            raise KeyError(run_id)
        path = self.base_dir / run_id / "run.sqlite"
        if not path.exists():
            raise KeyError(run_id)
        return path

    @staticmethod
    def _integrity(store: StrategyStore) -> dict[str, Any]:
        path = store.path
        integrity_path = path.parent / "integrity.json"
        if not integrity_path.exists():
            return {"verified": False, "reason": "missing integrity manifest"}
        try:
            manifest = json.loads(integrity_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise TypeError("expected object")
            run_id = store.run_payload()["run_id"]
            expected_files = manifest.get("files")
            if expected_files is None:
                expected_files = {"run.sqlite": manifest["run_sqlite_sha256"]}
            if not isinstance(expected_files, dict):
                raise TypeError("files must be an object")
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            return {"verified": False, "reason": f"invalid integrity manifest: {exc}"}
        checks = {}
        for name, expected in expected_files.items():
            if name not in {"run.sqlite", "manifest.json", "analysis.json", "summary.md"}:
                checks[name] = {
                    "verified": False,
                    "expected": expected,
                    "actual": None,
                    "reason": "unsupported integrity path",
                }
                continue
            candidate = path.parent / name
            actual = (
                (store.snapshot_hash() if name == "run.sqlite" else _file_hash(candidate))
                if candidate.is_file() and not candidate.is_symlink()
                else None
            )
            checks[name] = {
                "verified": actual is not None and actual == expected,
                "expected": expected,
                "actual": actual,
            }
        return {
            "verified": manifest.get("run_id") == run_id
            and set(checks) == {"run.sqlite", "manifest.json", "analysis.json", "summary.md"}
            and manifest.get("run_sqlite_sha256") == expected_files.get("run.sqlite")
            and all(item["verified"] for item in checks.values()),
            "files": checks,
        }


__all__ = ["StrategyCatalog"]
