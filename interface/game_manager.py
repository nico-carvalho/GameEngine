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
from typing import Any

from interface.game_session import GameSession, build_session


class GameManager:
    """Tracks all active game sessions.

    Also owns a shared :class:`ThreadPoolExecutor` used by sessions to
    run AI agents off the asyncio loop.
    """

    def __init__(self, max_workers: int = 4, reconnect_grace: float = 120) -> None:
        self.reconnect_grace = reconnect_grace
        self._sessions: dict[str, GameSession] = {}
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
        seat_agents: list[str],
        seed: int | None = None,
        game_options: dict[str, Any] | None = None,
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
        session = self._sessions.pop(session_id, None)
        if session is not None:
            if session.expiry:
                session.expiry.cancel()
            session.closed = True
            session.revision += 1
            if session.advancement_task is not None:
                session.advancement_task.cancel()

    def active_sessions(self) -> list[GameSession]:
        return list(self._sessions.values())

    def gc_older_than(self, max_age_sec: float) -> int:
        """Drop sessions older than ``max_age_sec``. Returns count removed."""
        now = time.time()
        stale = [
            sid
            for sid, s in self._sessions.items()
            if not s.listeners and not s.expiry and now - s.created_at > max_age_sec
        ]
        for sid in stale:
            self.remove(sid)
        return len(stale)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        for session_id in list(self._sessions):
            self.remove(session_id)
        self.executor.shutdown(wait=False, cancel_futures=True)
