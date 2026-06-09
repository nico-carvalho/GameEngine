"""
Visual interface package.

Provides a web-based UI for the Game Engine that follows Option C from
INTERFACE.md: a common application shell (session management, agent
controls, replay, leaderboard) combined with per-game ``GameViewAdapter``
and JavaScript renderer classes.

Entry points:
    - :mod:`interface.server` — FastAPI application + WebSocket endpoints
    - :mod:`interface.view_adapter` — ``GameViewAdapter`` abstract base
    - :mod:`interface.adapters` — per-game view adapters
"""

from interface.view_adapter import GameViewAdapter

__all__ = ["GameViewAdapter"]
