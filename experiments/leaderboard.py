"""
Persistent Elo leaderboard.

Tracks agent Elo ratings across experiments. Ratings are stored in a
JSON file and updated after each tournament or batch of matches.

File structure::

    logs/
      leaderboard.json

Schema:
  {
    "<game>": {
      "<agent_label>": {
        "elo": float,
        "games_played": int,
        "wins": int,
        "last_updated": str
      }
    }
  }
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from engine.environment import MatchResult

# Matches labels like "Heuristic #1", "MCTS #2", etc.
_NUMBERED_LABEL_RE = re.compile(r"^(.*?)\s+#\d+$")


def _base_label(label: str) -> str:
    """Strip trailing ' #N' from self-play slot labels, returning the base name."""
    m = _NUMBERED_LABEL_RE.match(label)
    return m.group(1) if m else label


DEFAULT_LEADERBOARD_DIR = "logs"
DEFAULT_LEADERBOARD_FILE = "leaderboard.json"
DEFAULT_INITIAL_ELO = 1500.0
DEFAULT_K_FACTOR = 32.0


class AgentRating:
    """Rating record for a single agent."""

    def __init__(
        self,
        elo: float = DEFAULT_INITIAL_ELO,
        games_played: int = 0,
        wins: int = 0,
        last_updated: Optional[str] = None,
    ) -> None:
        self.elo = elo
        self.games_played = games_played
        self.wins = wins
        self.last_updated = last_updated or datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "elo": round(self.elo, 1),
            "games_played": self.games_played,
            "wins": self.wins,
            "last_updated": self.last_updated,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AgentRating:
        return cls(
            elo=data.get("elo", DEFAULT_INITIAL_ELO),
            games_played=data.get("games_played", 0),
            wins=data.get("wins", 0),
            last_updated=data.get("last_updated"),
        )


class EloLeaderboard:
    """Persistent Elo leaderboard across games and agents.

    Args:
        log_dir: Directory for leaderboard storage.
        log_file: Name of the leaderboard JSON file.
        initial_elo: Starting Elo for new agents.
        k_factor: Elo K-factor for rating updates.
    """

    def __init__(
        self,
        log_dir: str = DEFAULT_LEADERBOARD_DIR,
        log_file: str = DEFAULT_LEADERBOARD_FILE,
        initial_elo: float = DEFAULT_INITIAL_ELO,
        k_factor: float = DEFAULT_K_FACTOR,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.file_path = self.log_dir / log_file
        self.initial_elo = initial_elo
        self.k_factor = k_factor
        self._data: Dict[str, Dict[str, AgentRating]] = {}
        self._load()

    # ------------------------------------------------------------------
    # Elo update
    # ------------------------------------------------------------------

    def update_from_match(
        self,
        game: str,
        match: MatchResult,
    ) -> None:
        """Update Elo ratings from a single 2-player match result.

        Self-play matches (e.g. "Heuristic #1" vs "Heuristic #2") are
        normalised to their base label ("Heuristic") before storage.
        Elo is NOT updated for self-play because both sides are identical
        implementations and the rating would just random-walk with zero
        long-run drift.  Games-played and win counts are still recorded
        under the base label.
        """
        if len(match.agent_labels) != 2:
            return

        raw0, raw1 = match.agent_labels[0], match.agent_labels[1]
        base0, base1 = _base_label(raw0), _base_label(raw1)

        r0 = self._get_or_create(game, base0)
        r1 = self._get_or_create(game, base1)

        is_self_play = base0 == base1

        if not is_self_play:
            e0 = 1.0 / (1.0 + 10.0 ** ((r1.elo - r0.elo) / 400.0))
            e1 = 1.0 - e0

            s0 = match.rewards.get(0, 0.5)
            s1 = match.rewards.get(1, 0.5)

            r0.elo += self.k_factor * (s0 - e0)
            r1.elo += self.k_factor * (s1 - e1)

        now = datetime.now(timezone.utc).isoformat()

        # Always track game counts, even for self-play.
        r0.games_played += 1
        r0.last_updated = now
        if not is_self_play:
            r1.games_played += 1
            r1.last_updated = now

        if match.winner == 0:
            r0.wins += 1
        elif match.winner == 1:
            if is_self_play:
                # Both slots are the same agent; credit the win to the same entry.
                r0.wins += 1
            else:
                r1.wins += 1

    def update_from_matches(
        self,
        game: str,
        matches: List[MatchResult],
    ) -> None:
        """Batch update from multiple matches."""
        for match in matches:
            self.update_from_match(game, match)
        self._save()

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_ratings(self, game: str) -> Dict[str, AgentRating]:
        """Get all agent ratings for a game."""
        return dict(self._data.get(game, {}))

    def get_ranking(self, game: str) -> List[Tuple[str, AgentRating]]:
        """Get agents ranked by Elo for a game, highest first."""
        ratings = self.get_ratings(game)
        return sorted(ratings.items(), key=lambda x: x[1].elo, reverse=True)

    def get_rating(self, game: str, agent_label: str) -> Optional[AgentRating]:
        """Get a specific agent's rating."""
        return self._data.get(game, {}).get(agent_label)

    def list_games(self) -> List[str]:
        """List all games with ratings."""
        return sorted(self._data.keys())

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def display(self, game: Optional[str] = None) -> str:
        """Format the leaderboard for display."""
        lines = ["Elo Leaderboard", "=" * 60]

        games = [game] if game else self.list_games()
        if not games:
            lines.append("  (no ratings recorded)")
            return "\n".join(lines)

        for g in games:
            ranking = self.get_ranking(g)
            if not ranking:
                continue
            lines.append(f"\n  {g}")
            lines.append(f"  {'Rank':<6}{'Agent':<25}{'Elo':>8}{'Games':>8}{'Wins':>8}{'Win%':>8}")
            lines.append(f"  {'-' * 63}")
            for i, (label, rating) in enumerate(ranking, 1):
                wr = (rating.wins / rating.games_played * 100) if rating.games_played else 0
                lines.append(
                    f"  {i:<6}{label:<25}{rating.elo:>8.1f}"
                    f"{rating.games_played:>8}{rating.wins:>8}{wr:>7.1f}%"
                )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _get_or_create(self, game: str, agent_label: str) -> AgentRating:
        if game not in self._data:
            self._data[game] = {}
        if agent_label not in self._data[game]:
            self._data[game][agent_label] = AgentRating(elo=self.initial_elo)
        return self._data[game][agent_label]

    def _load(self) -> None:
        if not self.file_path.exists():
            self._data = {}
            return

        with open(self.file_path) as f:
            raw = json.load(f)

        self._data = {}
        for game, agents in raw.items():
            self._data[game] = {}
            for label, agent_data in agents.items():
                self._data[game][label] = AgentRating.from_dict(agent_data)

    def _save(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        raw: Dict[str, Any] = {}
        for game, agents in self._data.items():
            raw[game] = {label: rating.to_dict() for label, rating in agents.items()}
        with open(self.file_path, "w") as f:
            json.dump(raw, f, indent=2)

    def save(self) -> None:
        """Explicitly save the leaderboard to disk."""
        self._save()
