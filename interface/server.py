"""
FastAPI web server + WebSocket endpoint for the visual interface.

Endpoints:

* ``GET  /``                 — single-page app entry point.
* ``GET  /api/games``        — list available games and agents.
* ``GET  /api/leaderboard``  — current Elo leaderboard (per game).
* ``WS   /ws``               — bidirectional WebSocket for gameplay.

The WebSocket speaks the tiny JSON protocol defined in
:mod:`interface.protocol`. A single connection can create and subscribe
to any number of sessions — each ``create_game`` returns a ``session_id``
that subsequent ``action`` messages reference.

Run locally::

    python -m cli.serve_ui --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from interface import protocol as proto
from interface.game_manager import GameManager
from interface.game_session import GameSession, MoveRecord
from interface.registry import (
    list_agents_manifest,
    list_games_manifest,
)

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app(manager: GameManager | None = None) -> FastAPI:
    """Build the FastAPI application.

    Args:
        manager: Optional preconfigured :class:`GameManager`. If omitted
            a fresh one is instantiated.
    """
    app = FastAPI(title="Game Engine UI", version="0.1.0")
    app.state.manager = manager or GameManager()

    if _STATIC_DIR.exists():
        app.mount(
            "/static",
            StaticFiles(directory=str(_STATIC_DIR)),
            name="static",
        )

    # ------------------------------------------------------------------
    # HTTP endpoints
    # ------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    async def index() -> FileResponse:
        index_path = _TEMPLATE_DIR / "index.html"
        if not index_path.exists():
            return HTMLResponse(
                "<h1>UI not installed</h1>"
                "<p>templates/index.html missing.</p>",
                status_code=500,
            )
        return FileResponse(str(index_path))

    @app.get("/api/games")
    async def api_games() -> JSONResponse:
        return JSONResponse(
            {
                "games": list_games_manifest(),
                "agents": list_agents_manifest(),
            }
        )

    @app.get("/api/leaderboard")
    async def api_leaderboard() -> JSONResponse:
        try:
            from experiments.leaderboard import EloLeaderboard
            board = EloLeaderboard()
            data: dict[str, Any] = {}
            for game in board.list_games():
                ranking = board.get_ranking(game)
                data[game] = [
                    {
                        "label": label,
                        "elo": rating.elo,
                        "games_played": rating.games_played,
                        "wins": rating.wins,
                    }
                    for label, rating in ranking
                ]
            return JSONResponse({"leaderboard": data})
        except Exception as exc:  # pragma: no cover - best effort
            logger.warning("Failed to load leaderboard: %s", exc)
            return JSONResponse({"leaderboard": {}, "error": str(exc)})

    # ------------------------------------------------------------------
    # WebSocket endpoint
    # ------------------------------------------------------------------

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        conn = _WebSocketConnection(app.state.manager, websocket)
        try:
            await conn.send_hello()
            while True:
                try:
                    raw = await websocket.receive_text()
                except WebSocketDisconnect:
                    break
                try:
                    message = json.loads(raw)
                except json.JSONDecodeError:
                    await websocket.send_json(
                        proto.error("Invalid JSON payload")
                    )
                    continue
                try:
                    await conn.handle(message)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.exception("WS handler error")
                    await websocket.send_json(
                        proto.error(str(exc), kind=type(exc).__name__)
                    )
        finally:
            logger.debug("WebSocket closed")

    @app.on_event("shutdown")
    async def _shutdown() -> None:  # pragma: no cover - lifecycle
        app.state.manager.shutdown()

    return app


# ---------------------------------------------------------------------------
# WebSocket connection handler
# ---------------------------------------------------------------------------

class _WebSocketConnection:
    """Per-WebSocket handler. Tracks which session this client subscribes to."""

    def __init__(self, manager: GameManager, websocket: WebSocket) -> None:
        self.manager = manager
        self.websocket = websocket

    async def send_hello(self) -> None:
        await self.websocket.send_json(
            {
                "type": proto.MSG_HELLO,
                "games": list_games_manifest(),
                "agents": list_agents_manifest(),
            }
        )

    async def handle(self, message: dict[str, Any]) -> None:
        mtype = message.get("type")
        if mtype == proto.MSG_PING:
            await self.websocket.send_json({"type": proto.MSG_PONG})
            return
        if mtype == proto.MSG_LIST_GAMES:
            await self.send_hello()
            return
        if mtype == proto.MSG_CREATE_GAME:
            await self._handle_create(message)
            return
        if mtype == proto.MSG_SUBSCRIBE:
            await self._handle_subscribe(message)
            return
        if mtype == proto.MSG_ACTION:
            await self._handle_action(message)
            return
        if mtype == proto.MSG_UNDO:
            await self._handle_undo(message)
            return
        await self.websocket.send_json(
            proto.error(f"Unknown message type: {mtype!r}")
        )

    # ------------------------------------------------------------------
    # Command handlers
    # ------------------------------------------------------------------

    async def _handle_create(self, message: dict[str, Any]) -> None:
        game_key = message.get("game")
        players = message.get("players") or []
        seed = message.get("seed")
        options = message.get("game_options") or {}

        if not isinstance(players, list) or not players:
            await self.websocket.send_json(
                proto.error("'players' must be a non-empty list")
            )
            return
        if not isinstance(game_key, str):
            await self.websocket.send_json(
                proto.error("'game' is required")
            )
            return

        session = self.manager.create_session(
            game_key=game_key,
            seat_agents=players,
            seed=seed if seed is None or isinstance(seed, int) else None,
            game_options=options if isinstance(options, dict) else None,
        )

        await self.websocket.send_json(
            {
                "type": proto.MSG_GAME_CREATED,
                "session_id": session.session_id,
                "game": session.game_key,
                "num_players": session.game.num_players,
                "viewer_pid": session.viewer_pid,
                "seed": session.seed,
                "agents": session.agent_keys,
            }
        )

        await self._run_until_human_or_terminal(session)

    async def _handle_subscribe(self, message: dict[str, Any]) -> None:
        sid = message.get("session_id")
        if not sid:
            await self.websocket.send_json(proto.error("'session_id' required"))
            return
        session = self.manager.get(sid)
        viewer_pid = message.get("viewer_pid")
        if isinstance(viewer_pid, int):
            session.viewer_pid = viewer_pid
        await self._send_state(session)

    async def _handle_action(self, message: dict[str, Any]) -> None:
        sid = message.get("session_id")
        if not sid:
            await self.websocket.send_json(proto.error("'session_id' required"))
            return
        session = self.manager.get(sid)
        raw_action = message.get("action")
        if not isinstance(raw_action, dict):
            await self.websocket.send_json(proto.error("'action' must be a dict"))
            return

        record = session.apply_human_action(raw_action)
        await self._broadcast_move(session, record)
        await self._run_until_human_or_terminal(session)

    async def _handle_undo(self, message: dict[str, Any]) -> None:
        sid = message.get("session_id")
        if not sid:
            await self.websocket.send_json(proto.error("'session_id' required"))
            return
        session = self.manager.get(sid)
        undone = session.undo_last()
        if undone is None:
            await self.websocket.send_json(
                proto.error("Nothing to undo")
            )
            return
        await self._send_state(session)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _run_until_human_or_terminal(self, session: GameSession) -> None:
        async def on_move(record: MoveRecord) -> None:
            await self._broadcast_move(session, record)
            await self._send_state(session)

        async def on_thinking(pid: int, label: str) -> None:
            await self.websocket.send_json(
                {
                    "type": proto.MSG_AGENT_THINKING,
                    "session_id": session.session_id,
                    "player_id": pid,
                    "label": label,
                }
            )

        await session.advance_until_human(
            on_move=on_move,
            on_thinking=on_thinking,
            executor=self.manager.executor,
        )

        await self._send_state(session)

        if session.is_terminal():
            await self.websocket.send_json(
                {
                    "type": proto.MSG_GAME_OVER,
                    "session_id": session.session_id,
                    "rewards": session.rewards(),
                    "winner": session.winner(),
                }
            )

    async def _broadcast_move(
        self, session: GameSession, record: MoveRecord
    ) -> None:
        await self.websocket.send_json(
            {
                "type": proto.MSG_ACTION_LOG,
                "session_id": session.session_id,
                "turn": record.turn,
                "player_id": record.player_id,
                "label": record.label,
                "is_chance": record.is_chance,
            }
        )

    async def _send_state(self, session: GameSession) -> None:
        payload = session.full_state_message()
        payload["type"] = proto.MSG_STATE_UPDATE
        payload["history"] = session.history_payload()
        await self.websocket.send_json(payload)


# Importable ``app`` for ``uvicorn interface.server:app``.
app = create_app()
