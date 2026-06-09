"""
Experiment logging system.

Appends structured experiment records (tournaments, benchmarks, tuning runs)
to a JSONL file for later analysis. Each record is one line of JSON.

Directory structure::

    logs/
      experiments.jsonl     (append-only log)

Each record contains:
  - experiment_id (UUID)
  - type (tournament, benchmark, tuning, etc.)
  - timestamp
  - game
  - config (agents, params, etc.)
  - results (win rates, elo, fitness, etc.)
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_LOG_DIR = "logs"
DEFAULT_LOG_FILE = "experiments.jsonl"


class ExperimentRecord:
    """A single experiment record."""

    def __init__(
        self,
        experiment_type: str,
        game: str,
        config: Dict[str, Any],
        results: Dict[str, Any],
        notes: str = "",
        experiment_id: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> None:
        self.experiment_id = experiment_id or str(uuid.uuid4())[:12]
        self.experiment_type = experiment_type
        self.game = game
        self.config = config
        self.results = results
        self.notes = notes
        self.timestamp = timestamp or datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "type": self.experiment_type,
            "game": self.game,
            "timestamp": self.timestamp,
            "config": self.config,
            "results": self.results,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ExperimentRecord:
        return cls(
            experiment_type=data["type"],
            game=data["game"],
            config=data["config"],
            results=data["results"],
            notes=data.get("notes", ""),
            experiment_id=data.get("experiment_id"),
            timestamp=data.get("timestamp"),
        )

    def __repr__(self) -> str:
        return (
            f"Experiment({self.experiment_id} | {self.experiment_type} | "
            f"{self.game} | {self.timestamp[:19]})"
        )


class ExperimentLogger:
    """Append-only experiment logger.

    Args:
        log_dir: Directory for log files.
        log_file: Name of the JSONL log file.
    """

    def __init__(
        self,
        log_dir: str = DEFAULT_LOG_DIR,
        log_file: str = DEFAULT_LOG_FILE,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_path = self.log_dir / log_file

    def log(
        self,
        experiment_type: str,
        game: str,
        config: Dict[str, Any],
        results: Dict[str, Any],
        notes: str = "",
    ) -> ExperimentRecord:
        """Log an experiment and return the record."""
        record = ExperimentRecord(
            experiment_type=experiment_type,
            game=game,
            config=config,
            results=results,
            notes=notes,
        )
        self._append(record)
        return record

    def log_tournament(
        self,
        game: str,
        agents: List[str],
        games_per_matchup: int,
        win_rates: Dict[str, float],
        elo_ratings: Optional[Dict[str, float]] = None,
        notes: str = "",
    ) -> ExperimentRecord:
        """Convenience method for tournament logging."""
        config = {
            "agents": agents,
            "games_per_matchup": games_per_matchup,
        }
        results: Dict[str, Any] = {"win_rates": win_rates}
        if elo_ratings:
            results["elo_ratings"] = elo_ratings
        return self.log("tournament", game, config, results, notes)

    def log_tuning(
        self,
        game: str,
        agent_type: str,
        generations: int,
        population_size: int,
        best_config: Dict[str, float],
        best_fitness: float,
        notes: str = "",
    ) -> ExperimentRecord:
        """Convenience method for GA tuning logging."""
        config = {
            "agent_type": agent_type,
            "generations": generations,
            "population_size": population_size,
        }
        results = {
            "best_config": best_config,
            "best_fitness": best_fitness,
        }
        return self.log("tuning", game, config, results, notes)

    def load_all(self) -> List[ExperimentRecord]:
        """Load all experiment records from the log."""
        if not self.log_path.exists():
            return []
        records = []
        with open(self.log_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(ExperimentRecord.from_dict(json.loads(line)))
        return records

    def load_by_type(self, experiment_type: str) -> List[ExperimentRecord]:
        """Load records of a specific type."""
        return [r for r in self.load_all() if r.experiment_type == experiment_type]

    def load_by_game(self, game: str) -> List[ExperimentRecord]:
        """Load records for a specific game."""
        return [r for r in self.load_all() if r.game == game]

    def summary(self, last_n: int = 20) -> str:
        """Human-readable summary of recent experiments."""
        records = self.load_all()
        lines = [f"Experiment Log ({len(records)} total records)", "=" * 50]

        if not records:
            lines.append("  (no experiments logged)")
            return "\n".join(lines)

        recent = records[-last_n:]
        for r in reversed(recent):
            ts = r.timestamp[:19]
            lines.append(f"  [{r.experiment_id}] {ts} | {r.experiment_type:>12s} | {r.game}")
            if r.experiment_type == "tournament" and "win_rates" in r.results:
                wr = r.results["win_rates"]
                parts = [f"{k}={v:.1%}" for k, v in wr.items()]
                lines.append(f"    Win rates: {', '.join(parts)}")
            elif r.experiment_type == "tuning" and "best_fitness" in r.results:
                lines.append(f"    Best fitness: {r.results['best_fitness']:.4f}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _append(self, record: ExperimentRecord) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record.to_dict()) + "\n")
