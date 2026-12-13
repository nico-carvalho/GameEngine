"""Immutable per-run SQLite event store and artifact catalog."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from strategy.types import DecisionEvent, StrategyClaim, StrategyExperimentSpec

SCHEMA_VERSION = 6


class StrategyStore:
    def __init__(self, path: str | Path, *, create: bool = False) -> None:
        self.path = Path(path)
        if create:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        if create:
            self._create_schema()

    def snapshot_hash(self) -> str:
        """Hash the SQLite page image including committed WAL pages, even with live readers."""
        # A quiescent, read-only snapshot needs no full database allocation.
        wal = self.path.with_name(self.path.name + "-wal")
        if not self.connection.total_changes and (not wal.exists() or wal.stat().st_size == 0):
            with self.path.open("rb") as handle:
                return hashlib.file_digest(handle, "sha256").hexdigest()
        return hashlib.sha256(self.connection.serialize()).hexdigest()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> StrategyStore:
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS run (
                run_id TEXT PRIMARY KEY, schema_version INTEGER NOT NULL,
                created_at TEXT NOT NULL, status TEXT NOT NULL,
                spec_json TEXT NOT NULL, provenance_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS matches (
                match_id TEXT PRIMARY KEY, run_id TEXT NOT NULL,
                game_key TEXT NOT NULL, player_count INTEGER NOT NULL,
                seed INTEGER NOT NULL, block_key TEXT NOT NULL,
                profile TEXT NOT NULL,
                model_by_seat_json TEXT NOT NULL, winner INTEGER,
                rewards_json TEXT NOT NULL DEFAULT '{}', turns INTEGER NOT NULL DEFAULT 0,
                state_metrics_json TEXT NOT NULL DEFAULT '{}',
                clean INTEGER NOT NULL DEFAULT 1, holdout INTEGER NOT NULL DEFAULT 0,
                intervention INTEGER NOT NULL DEFAULT 0,
                treatment TEXT, treatment_player INTEGER,
                treatment_action_json TEXT,
                treatment_actions_json TEXT,
                FOREIGN KEY(run_id) REFERENCES run(run_id)
            );
            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
                turn INTEGER NOT NULL, player_id INTEGER NOT NULL,
                agent_label TEXT NOT NULL, phase TEXT NOT NULL,
                action_json TEXT NOT NULL, action_family TEXT NOT NULL,
                position_key TEXT NOT NULL, legal_count INTEGER NOT NULL,
                legal_actions_json TEXT NOT NULL DEFAULT '[]',
                elapsed_sec REAL NOT NULL, state_features_json TEXT NOT NULL,
                post_state_features_json TEXT NOT NULL DEFAULT '{}',
                action_features_json TEXT NOT NULL, search_json TEXT NOT NULL,
                FOREIGN KEY(match_id) REFERENCES matches(match_id)
            );
            CREATE TABLE IF NOT EXISTS chance_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, match_id TEXT NOT NULL,
                turn INTEGER NOT NULL, action_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS claims (
                id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                question_key TEXT NOT NULL, claim_json TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES run(run_id)
            );
            CREATE TABLE IF NOT EXISTS aggregates (
                run_id TEXT NOT NULL, section TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY(run_id, section),
                FOREIGN KEY(run_id) REFERENCES run(run_id)
            );
            CREATE INDEX IF NOT EXISTS decisions_match_idx ON decisions(match_id);
            CREATE INDEX IF NOT EXISTS decisions_family_idx ON decisions(action_family);
            CREATE INDEX IF NOT EXISTS decisions_position_idx ON decisions(position_key);
            """
        )
        self.connection.commit()

    def schema_version(self) -> int:
        row = self.connection.execute("SELECT schema_version FROM run LIMIT 1").fetchone()
        return int(row[0]) if row is not None else 0

    def migrate(self) -> tuple[int, int]:
        """Upgrade a legacy run in place and return ``(old, new)`` versions."""
        old_version = self.schema_version()
        columns = {
            row[1] for row in self.connection.execute("PRAGMA table_info(matches)").fetchall()
        }
        run = self.connection.execute("SELECT spec_json FROM run LIMIT 1").fetchone()
        spec = json.loads(run[0]) if run is not None else {}
        default_profile = str(spec.get("profile", "tournament"))
        if "profile" not in columns:
            self.connection.execute(
                "ALTER TABLE matches ADD COLUMN profile TEXT NOT NULL DEFAULT 'tournament'"
            )
            self.connection.execute("UPDATE matches SET profile=?", (default_profile,))
        if "treatment_action_json" not in columns:
            self.connection.execute("ALTER TABLE matches ADD COLUMN treatment_action_json TEXT")
        if "treatment_actions_json" not in columns:
            self.connection.execute("ALTER TABLE matches ADD COLUMN treatment_actions_json TEXT")
        if "state_metrics_json" not in columns:
            self.connection.execute(
                "ALTER TABLE matches ADD COLUMN state_metrics_json TEXT NOT NULL DEFAULT '{}'"
            )
        decision_columns = {
            row[1] for row in self.connection.execute("PRAGMA table_info(decisions)").fetchall()
        }
        if "legal_actions_json" not in decision_columns:
            self.connection.execute(
                "ALTER TABLE decisions ADD COLUMN legal_actions_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "post_state_features_json" not in decision_columns:
            self.connection.execute(
                "ALTER TABLE decisions ADD COLUMN post_state_features_json TEXT NOT NULL DEFAULT '{}'"
            )
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS aggregates (
                run_id TEXT NOT NULL, section TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY(run_id, section),
                FOREIGN KEY(run_id) REFERENCES run(run_id)
            )"""
        )
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS decisions_position_idx ON decisions(position_key)"
        )
        self.connection.execute("UPDATE run SET schema_version=?", (SCHEMA_VERSION,))
        self.connection.commit()
        return old_version, SCHEMA_VERSION

    def begin_run(
        self,
        run_id: str,
        spec: StrategyExperimentSpec,
        provenance: dict[str, Any],
    ) -> None:
        self.connection.execute(
            "INSERT INTO run VALUES (?, ?, ?, ?, ?, ?)",
            (
                run_id,
                SCHEMA_VERSION,
                datetime.now(UTC).isoformat(),
                "running",
                _json(spec.to_dict()),
                _json(provenance),
            ),
        )
        self.connection.commit()

    def finish_run(self, run_id: str, status: str = "complete") -> None:
        self.connection.execute("UPDATE run SET status=? WHERE run_id=?", (status, run_id))
        self.connection.commit()

    def set_run_status(self, run_id: str, status: str) -> None:
        self.finish_run(run_id, status)

    def match_is_complete(self, match_id: str) -> bool:
        row = self.connection.execute(
            "SELECT rewards_json FROM matches WHERE match_id=?", (match_id,)
        ).fetchone()
        return row is not None and row[0] != "{}"

    def discard_incomplete_match(self, match_id: str) -> None:
        """Remove a deterministic partial match before a safe resume."""
        if self.match_is_complete(match_id):
            raise ValueError(f"cannot discard completed match {match_id}")
        self.connection.execute("DELETE FROM decisions WHERE match_id=?", (match_id,))
        self.connection.execute("DELETE FROM chance_events WHERE match_id=?", (match_id,))
        self.connection.execute("DELETE FROM matches WHERE match_id=?", (match_id,))
        self.connection.commit()

    def add_match(
        self,
        *,
        match_id: str,
        run_id: str,
        game_key: str,
        player_count: int,
        seed: int,
        block_key: str,
        profile: str = "tournament",
        model_by_seat: dict[int, str],
        holdout: bool,
        intervention: bool = False,
        treatment: str | None = None,
        treatment_player: int | None = None,
        treatment_action: Any | None = None,
        treatment_actions: list[Any] | None = None,
    ) -> None:
        self.connection.execute(
            "INSERT INTO matches(match_id,run_id,game_key,player_count,seed,block_key,profile,"
            "model_by_seat_json,holdout,intervention,treatment,treatment_player,"
            "treatment_action_json,treatment_actions_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                match_id,
                run_id,
                game_key,
                player_count,
                seed,
                block_key,
                profile,
                _json(model_by_seat),
                int(holdout),
                int(intervention),
                treatment,
                treatment_player,
                _json(treatment_action) if treatment_action is not None else None,
                _json(treatment_actions) if treatment_actions is not None else None,
            ),
        )
        self.connection.commit()

    def add_decision(self, event: DecisionEvent) -> None:
        self.connection.execute(
            """INSERT INTO decisions(
                match_id,turn,player_id,agent_label,phase,action_json,action_family,
                position_key,legal_count,legal_actions_json,elapsed_sec,state_features_json,
                post_state_features_json,action_features_json,search_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                event.match_id,
                event.turn,
                event.player_id,
                event.agent_label,
                event.phase,
                _json(event.action),
                event.action_family,
                event.position_key,
                event.legal_count,
                _json(event.legal_actions),
                event.elapsed_sec,
                _json(event.state_features),
                _json(event.post_state_features),
                _json(event.action_features),
                _json(event.search),
            ),
        )

    def add_chance(self, match_id: str, turn: int, action: Any) -> None:
        self.connection.execute(
            "INSERT INTO chance_events(match_id,turn,action_json) VALUES (?,?,?)",
            (match_id, turn, _json(action)),
        )

    def complete_match(self, match_id: str, result: Any) -> None:
        self.connection.execute(
            "UPDATE matches SET winner=?,rewards_json=?,turns=?,state_metrics_json=?,clean=? "
            "WHERE match_id=?",
            (
                result.winner,
                _json(result.rewards),
                result.num_turns,
                _json(getattr(result, "state_metrics", {})),
                int(getattr(result, "score_eligible", result.terminated_cleanly)),
                match_id,
            ),
        )
        self.connection.commit()

    def replace_analysis(
        self,
        run_id: str,
        payload: dict[str, Any],
        claims: Iterable[StrategyClaim],
    ) -> None:
        """Atomically replace derived claims and versioned aggregate sections."""
        sections = {key: value for key, value in payload.items() if key != "run"}
        with self.connection:
            if payload.get("finalization", {}).get("complete"):
                self.connection.execute(
                    "UPDATE run SET status='publishing' WHERE run_id=?", (run_id,)
                )
            self.connection.execute("DELETE FROM claims WHERE run_id=?", (run_id,))
            self.connection.executemany(
                "INSERT INTO claims(run_id,question_key,claim_json) VALUES (?,?,?)",
                ((run_id, claim.question_key, _json(claim.to_dict())) for claim in claims),
            )
            self.connection.execute("DELETE FROM aggregates WHERE run_id=?", (run_id,))
            self.connection.executemany(
                "INSERT INTO aggregates(run_id,section,payload_json) VALUES (?,?,?)",
                ((run_id, section, _json(value)) for section, value in sections.items()),
            )

            if payload.get("finalization", {}).get("complete"):
                self.connection.execute(
                    "INSERT INTO aggregates VALUES (?, '_pending_sha256', ?)",
                    (run_id, _json(self._pending_hash())),
                )

    def _pending_hash(self) -> str:
        """Bind the unexported result to its inputs within the finalization transaction."""
        digest = hashlib.sha256()
        for table in ("run", "matches", "decisions", "chance_events", "claims", "aggregates"):
            digest.update(table.encode())
            query = f"SELECT * FROM {table}"
            if table == "aggregates":
                query += " WHERE section != '_pending_sha256'"
            for row in self.connection.execute(query + " ORDER BY rowid"):
                digest.update(json.dumps(tuple(row), ensure_ascii=False).encode())
        return digest.hexdigest()

    def complete_publication(self, run_id: str) -> None:
        """Check and consume the transaction-local seal under the publication write lock."""
        if not self.connection.in_transaction:
            self.connection.execute("BEGIN IMMEDIATE")
        row = self.connection.execute(
            "SELECT payload_json FROM aggregates WHERE run_id=? AND section='_pending_sha256'",
            (run_id,),
        ).fetchone()
        if not row or row[0] != _json(self._pending_hash()):
            raise ValueError("finalization snapshot differs from pending database")
        self.connection.execute("DELETE FROM aggregates WHERE section='_pending_sha256'")
        self.connection.execute("UPDATE run SET status='complete' WHERE run_id=?", (run_id,))

    def run_payload(self) -> dict[str, Any]:
        row = self.connection.execute("SELECT * FROM run LIMIT 1").fetchone()
        if row is None:
            raise ValueError("strategy store has no run")
        return {
            "run_id": row["run_id"],
            "schema_version": row["schema_version"],
            "created_at": row["created_at"],
            "status": row["status"],
            "spec": json.loads(row["spec_json"]),
            "provenance": json.loads(row["provenance_json"]),
        }

    def rows(self, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        return [dict(row) for row in self.connection.execute(query, params).fetchall()]


def discover_runs(base_dir: str | Path = "artifacts/strategy") -> list[Path]:
    return sorted(Path(base_dir).glob("*/run.sqlite"), reverse=True)


def _json(value: Any) -> str:
    return json.dumps(value, default=_json_default, sort_keys=True, separators=(",", ":"))


def _json_default(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "to_tuple"):
        return value.to_tuple()
    if hasattr(value, "path") and hasattr(value, "captures"):
        return {"path": value.path, "captures": value.captures}
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return repr(value)


__all__ = ["SCHEMA_VERSION", "StrategyStore", "discover_runs"]
