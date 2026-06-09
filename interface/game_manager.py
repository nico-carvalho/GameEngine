"""
In-memory session manager for the visual interface.

The manager owns the set of live :class:`GameSession` instances keyed by
``session_id``. It is intentionally simple — sessions live in memory for
the lifetime of the server process. Adding persistence (e.g. SQLite)
later is straightforward: swap the internal dict for a persistence
layer with the same interface.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from interface.game_session import GameSession, build_session


class GameManager:
    """Tracks all active game sessions.

    Also owns a shared :class:`ThreadPoolExecutor` used by sessions to
    run AI agents off the asyncio loop.
    """

    def __init__(self, max_workers: int = 4) -> None:
        self._sessions: Dict[str, GameSession] = {}
        self.executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="game-session",
        )

    # ------------------------------------------------------------------
    # Session CRUD
    # ------------------------------------------------------------------

    def create_session(
        self,
        game_key: str,
        seat_agents: List[str],
        seed: Optional[int] = None,
        game_options: Optional[Dict[str, Any]] = None,
    ) -> GameSession:
        """Create and register a new session."""
        session = build_session(
            game_key=game_key,
            seat_agents=seat_agents,
            seed=seed,
            game_options=game_options,
        )
        self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> GameSession:
        if session_id not in self._sessions:
            raise KeyError(f"Unknown session: {session_id}")
        return self._sessions[session_id]

    def remove(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def active_sessions(self) -> List[GameSession]:
        return list(self._sessions.values())

    def gc_older_than(self, max_age_sec: float) -> int:
        """Drop sessions older than ``max_age_sec``. Returns count removed."""
        now = time.time()
        stale = [
            sid
            for sid, s in self._sessions.items()
            if now - s.created_at > max_age_sec
        ]
        for sid in stale:
            self._sessions.pop(sid, None)
        return len(stale)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        self._sessions.clear()
        self.executor.shutdown(wait=False, cancel_futures=True)
