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
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_CONFIG_DIR = "configs"


class ConfigEntry:
    """A single versioned configuration."""

    def __init__(
        self,
        game: str,
        agent_type: str,
        version: int,
        params: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
        created_at: Optional[str] = None,
    ) -> None:
        self.game = game
        self.agent_type = agent_type
        self.version = version
        self.params = params
        self.metadata = metadata or {}
        self.created_at = created_at or datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "game": self.game,
            "agent_type": self.agent_type,
            "version": self.version,
            "created_at": self.created_at,
            "params": self.params,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ConfigEntry:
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
        params: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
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
        version: Optional[int] = None,
    ) -> ConfigEntry:
        """Load an agent config by game, type, and optional version.

        If version is None, loads the latest version.
        Raises FileNotFoundError if the config doesn't exist.
        """
        if version is not None:
            path = self._version_path(game, agent_type, version)
        else:
            path = self._latest_path(game, agent_type)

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
        if not path.exists():
            raise FileNotFoundError(
                f"No best config found: game={game}, agent={agent_type}"
            )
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
        version: Optional[int] = None,
        metadata_update: Optional[Dict[str, Any]] = None,
    ) -> ConfigEntry:
        """Promote an existing version or latest config to ``best_model.json``."""
        entry = self.load(game, agent_type, version=version)
        if metadata_update:
            entry.metadata.update(metadata_update)
        best_path = self._best_path(game, agent_type)
        best_path.parent.mkdir(parents=True, exist_ok=True)
        with open(best_path, "w") as f:
            json.dump(entry.to_dict(), f, indent=2)
        return entry

    def list_versions(self, game: str, agent_type: str) -> List[ConfigEntry]:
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

    def list_games(self) -> List[str]:
        """List all games that have configs."""
        if not self.base_dir.exists():
            return []
        return sorted(
            d.name for d in self.base_dir.iterdir() if d.is_dir()
        )

    def list_agents(self, game: str) -> List[str]:
        """List all agent types with configs for a game."""
        game_dir = self.base_dir / game
        if not game_dir.exists():
            return []
        return sorted(
            d.name for d in game_dir.iterdir() if d.is_dir()
        )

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
                lines.append(
                    f"    {agent}: {vcount} version(s){fitness}"
                )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _next_version(self, game: str, agent_type: str) -> int:
        existing = self.list_versions(game, agent_type)
        if not existing:
            return 1
        return max(e.version for e in existing) + 1
