"""
Configuration registry for saving, loading, and versioning agent configs.

Organizes configs in a directory tree::

    configs/
      <game>/
        <agent_type>/
          v001.json
          v002.json
          latest.json  (copy to most recent)
          best_model.json  (copy to best promoted version)

Each config file stores:
  - version number
  - creation timestamp
  - game name
  - agent type
  - parameter dictionary
  - optional metadata (fitness, source experiment, notes)
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_DIR = "configs"


class ConfigEntry:
    """A single versioned configuration."""

    def __init__(
        self,
        game: str,
        agent_type: str,
        version: int,
        params: dict[str, Any],
        metadata: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> None:
        self.game = game
        self.agent_type = agent_type
        self.version = version
        self.params = params
        self.metadata = metadata or {}
        self.created_at = created_at or datetime.now(UTC).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "game": self.game,
            "agent_type": self.agent_type,
            "version": self.version,
            "created_at": self.created_at,
            "params": self.params,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConfigEntry:
        return cls(
            game=data["game"],
            agent_type=data["agent_type"],
            version=data["version"],
            params=data["params"],
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at"),
        )

    def __repr__(self) -> str:
        return (
            f"ConfigEntry(game={self.game!r}, agent={self.agent_type!r}, "
            f"v{self.version}, {len(self.params)} params)"
        )


class ConfigRegistry:
    """Persistent registry for versioned agent configurations.

    Args:
        base_dir: Root directory for config storage.
    """

    def __init__(self, base_dir: str = DEFAULT_CONFIG_DIR) -> None:
        self.base_dir = Path(base_dir)

    def _agent_dir(self, game: str, agent_type: str) -> Path:
        return self.base_dir / game / agent_type

    def _version_path(self, game: str, agent_type: str, version: int) -> Path:
        return self._agent_dir(game, agent_type) / f"v{version:03d}.json"

    def _latest_path(self, game: str, agent_type: str) -> Path:
        return self._agent_dir(game, agent_type) / "latest.json"

    def _best_path(self, game: str, agent_type: str) -> Path:
        return self._agent_dir(game, agent_type) / "best_model.json"

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def save(
        self,
        game: str,
        agent_type: str,
        params: dict[str, Any],
        metadata: dict[str, Any] | None = None,
    ) -> ConfigEntry:
        """Save a new version of an agent config.

        Automatically increments the version number.
        Returns the saved ConfigEntry.
        """
        agent_dir = self._agent_dir(game, agent_type)
        agent_dir.mkdir(parents=True, exist_ok=True)

        version = self._next_version(game, agent_type)
        entry = ConfigEntry(
            game=game,
            agent_type=agent_type,
            version=version,
            params=params,
            metadata=metadata,
        )

        version_path = self._version_path(game, agent_type, version)
        with open(version_path, "w") as f:
            json.dump(entry.to_dict(), f, indent=2)

        latest_path = self._latest_path(game, agent_type)
        shutil.copy2(version_path, latest_path)

        return entry

    def load(
        self,
        game: str,
        agent_type: str,
        version: int | None = None,
    ) -> ConfigEntry:
        """Load an agent config by game, type, and optional version.

        If version is None, loads the latest version.
        Raises FileNotFoundError if the config doesn't exist.
        """
        if version is not None:
            path = self._version_path(game, agent_type, version)
        else:
            path = self._latest_path(game, agent_type)

        if not path.exists() and self.base_dir == Path(DEFAULT_CONFIG_DIR):
            path = Path(__file__).parent / "config_defaults" / game / agent_type / path.name
        if not path.exists():
            raise FileNotFoundError(
                f"No config found: game={game}, agent={agent_type}, version={version}"
            )

        with open(path) as f:
            data = json.load(f)
        return ConfigEntry.from_dict(data)

    def load_best(self, game: str, agent_type: str) -> ConfigEntry:
        """Load the promoted best config for ``game``/``agent_type``."""
        path = self._best_path(game, agent_type)
        if not path.exists() and self.base_dir == Path(DEFAULT_CONFIG_DIR):
            path = Path(__file__).parent / "config_defaults" / game / agent_type / path.name
        if not path.exists():
            raise FileNotFoundError(f"No best config found: game={game}, agent={agent_type}")
        with open(path) as f:
            data = json.load(f)
        return ConfigEntry.from_dict(data)

    def load_preferred(self, game: str, agent_type: str) -> ConfigEntry:
        """Load ``best_model.json`` when present, otherwise ``latest.json``."""
        try:
            return self.load_best(game, agent_type)
        except FileNotFoundError:
            return self.load(game, agent_type)

    def mark_best(
        self,
        game: str,
        agent_type: str,
        *,
        version: int | None = None,
        metadata_update: dict[str, Any] | None = None,
        expected: tuple[ConfigEntry, ConfigEntry | None] | None = None,
    ) -> ConfigEntry:
        """Serialize publishers, then compare the snapshots inside the critical section."""
        lock = self._best_path(game, agent_type).with_suffix(".lock")
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("x"):
            pass
        try:
            entry = self.load(game, agent_type, version=version)
            if (entry.game, entry.agent_type) != (game, agent_type) or (
                version is not None and entry.version != version
            ):
                raise ValueError("candidate identity differs from selected registry path")
            if expected is not None:
                candidate, incumbent = expected
                try:
                    current = self.load_best(game, agent_type).to_dict()
                except FileNotFoundError:
                    current = None
                if entry.to_dict() != candidate.to_dict() or current != (
                    incumbent.to_dict() if incumbent else None
                ):
                    raise ValueError("candidate or incumbent changed during scoring")
            return self._publish_best(entry, metadata_update)
        finally:
            lock.unlink()

    def _publish_best(
        self, entry: ConfigEntry, metadata_update: dict[str, Any] | None
    ) -> ConfigEntry:
        """Promote an existing version or latest config to ``best_model.json``."""
        game, agent_type = entry.game, entry.agent_type
        if metadata_update:
            entry.metadata.update(metadata_update)
        best_path = self._best_path(game, agent_type)
        best_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(entry.to_dict(), indent=2, allow_nan=False)
        fd, temporary = tempfile.mkstemp(prefix=".best-", suffix=".json", dir=best_path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, best_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return entry

    def list_versions(self, game: str, agent_type: str) -> list[ConfigEntry]:
        """List all versions of an agent config, newest first."""
        agent_dir = self._agent_dir(game, agent_type)
        if not agent_dir.exists():
            return []

        entries = []
        for path in sorted(agent_dir.glob("v*.json"), reverse=True):
            with open(path) as f:
                data = json.load(f)
            entries.append(ConfigEntry.from_dict(data))
        return entries

    def list_games(self) -> list[str]:
        """List all games that have configs."""
        if not self.base_dir.exists():
            return []
        return sorted(d.name for d in self.base_dir.iterdir() if d.is_dir())

    def list_agents(self, game: str) -> list[str]:
        """List all agent types with configs for a game."""
        game_dir = self.base_dir / game
        if not game_dir.exists():
            return []
        return sorted(d.name for d in game_dir.iterdir() if d.is_dir())

    def summary(self) -> str:
        """Human-readable summary of all stored configs."""
        lines = ["Config Registry", "=" * 40]
        games = self.list_games()
        if not games:
            lines.append("  (empty)")
            return "\n".join(lines)

        for game in games:
            lines.append(f"\n  {game}/")
            for agent in self.list_agents(game):
                versions = self.list_versions(game, agent)
                latest = versions[0] if versions else None
                vcount = len(versions)
                fitness = ""
                if latest and "fitness" in latest.metadata:
                    fitness = f" | fitness={latest.metadata['fitness']:.4f}"
                lines.append(f"    {agent}: {vcount} version(s){fitness}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _next_version(self, game: str, agent_type: str) -> int:
        existing = self.list_versions(game, agent_type)
        if not existing:
            return 1
        return max(e.version for e in existing) + 1
