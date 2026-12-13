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

import asyncio
import json
import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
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


def create_app(
    manager: GameManager | None = None,
    *,
    strategy_dir: str | Path = "artifacts/strategy",
) -> FastAPI:
    """Build the FastAPI application.

    Args:
        manager: Optional preconfigured :class:`GameManager`. If omitted
            a fresh one is instantiated.
    """

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        yield
        application.state.manager.shutdown()

    app = FastAPI(title="Game Engine UI", version="0.1.0", lifespan=lifespan)
    app.state.manager = manager or GameManager()
    app.state.strategy_dir = Path(strategy_dir)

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
    async def index() -> Response:
        index_path = _TEMPLATE_DIR / "index.html"
        if not index_path.exists():
            return HTMLResponse(
                "<h1>UI not installed</h1><p>templates/index.html missing.</p>",
                status_code=500,
            )
        return FileResponse(str(index_path))

    @app.get("/analysis", response_class=HTMLResponse)
    async def strategy_atlas() -> FileResponse:
        return FileResponse(str(_TEMPLATE_DIR / "analysis.html"))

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

    @app.get("/api/strategy/runs")
    def api_strategy_runs() -> JSONResponse:
        from strategy.service import StrategyCatalog

        return JSONResponse({"runs": StrategyCatalog(app.state.strategy_dir).list_runs()})

    @app.get("/api/strategy/compare")
    def api_strategy_compare(run_ids: str) -> JSONResponse:
        from strategy.service import StrategyCatalog

        try:
            payload = StrategyCatalog(app.state.strategy_dir).compare_runs(
                [run_id for run_id in run_ids.split(",") if run_id]
            )
            return JSONResponse(payload)
        except KeyError:
            return JSONResponse({"error": "unknown strategy run"}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.get("/api/strategy/runs/{run_id}")
    def api_strategy_run(
        run_id: str,
        model: str | None = None,
        profile: str | None = None,
        phase: str | None = None,
        player_count: int | None = None,
    ) -> JSONResponse:
        from strategy.service import StrategyCatalog

        try:
            return JSONResponse(
                StrategyCatalog(app.state.strategy_dir).get_run(
                    run_id, model=model, profile=profile, phase=phase, player_count=player_count
                )
            )
        except KeyError:
            return JSONResponse({"error": "unknown strategy run"}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    @app.get("/api/strategy/runs/{run_id}/{section}")
    def api_strategy_section(run_id: str, section: str) -> JSONResponse:
        from strategy.service import StrategyCatalog

        try:
            payload = StrategyCatalog(app.state.strategy_dir).get_run(run_id)
        except KeyError:
            return JSONResponse({"error": "unknown strategy run"}, status_code=404)
        if section not in payload:
            return JSONResponse({"error": "unknown strategy section"}, status_code=404)
        return JSONResponse({section: payload[section]})

    @app.get("/api/strategy/runs/{run_id}/matches/{match_id}")
    def api_strategy_match(run_id: str, match_id: str) -> JSONResponse:
        from strategy.service import StrategyCatalog

        try:
            return JSONResponse(StrategyCatalog(app.state.strategy_dir).get_match(run_id, match_id))
        except KeyError:
            return JSONResponse({"error": "unknown strategy match"}, status_code=404)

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
                    await websocket.send_json(proto.error("Invalid JSON payload"))
                    continue
                try:
                    await conn.handle(message)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.exception("WS handler error")
                    await websocket.send_json(proto.error(str(exc), kind=type(exc).__name__))
        finally:
            conn.disconnect()
            logger.debug("WebSocket closed")

    return app


# ---------------------------------------------------------------------------
# WebSocket connection handler
# ---------------------------------------------------------------------------


class _WebSocketConnection:
    """Per-WebSocket handler. Tracks which session this client subscribes to."""

    def __init__(self, manager: GameManager, websocket: WebSocket) -> None:
        self.manager = manager
        self.websocket = websocket
        self.session: GameSession | None = None
        self.is_owner = False
        self.send_timeout = 1.0
        self.send_lock = asyncio.Lock()
        self.viewer_pid: int | None = -1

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
        if mtype == "detach":
            self.disconnect()
            return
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
        await self.websocket.send_json(proto.error(f"Unknown message type: {mtype!r}"))

    # ------------------------------------------------------------------
    # Command handlers
    # ------------------------------------------------------------------

    async def _handle_create(self, message: dict[str, Any]) -> None:
        game_key = message.get("game")
        players = message.get("players") or []
        seed = message.get("seed")
        options = message.get("game_options") or {}

        if not isinstance(players, list) or not players:
            await self.websocket.send_json(proto.error("'players' must be a non-empty list"))
            return
        if not isinstance(game_key, str):
            await self.websocket.send_json(proto.error("'game' is required"))
            return

        session = self.manager.create_session(
            game_key=game_key,
            seat_agents=players,
            seed=seed if seed is None or isinstance(seed, int) else None,
            game_options=options if isinstance(options, dict) else None,
        )

        self._attach(session, owner=True, viewer_pid=None)

        await self.websocket.send_json(
            {
                "type": proto.MSG_GAME_CREATED,
                "owner_token": session.owner_token,
                "session_id": session.session_id,
                "game": session.game_key,
                "num_players": session.game.num_players,
                "viewer_pid": session.viewer_pid,
                "seed": session.seed,
                "agents": session.agent_keys,
            }
        )

        await self._send_state(session)
        self._start_advance(session)

    async def _handle_subscribe(self, message: dict[str, Any]) -> None:
        sid = message.get("session_id")
        if not sid:
            await self.websocket.send_json(proto.error("'session_id' required"))
            return
        session = self.manager.get(sid)
        token = message.get("owner_token")
        owner = isinstance(token, str) and secrets.compare_digest(token, session.owner_token)
        viewer_pid = message.get("viewer_pid") if owner else -1
        if owner and (
            not isinstance(viewer_pid, int)
            or viewer_pid < 0
            or viewer_pid >= len(session.agents)
            or session.agents[viewer_pid] is not None
        ):
            viewer_pid = None
        self._attach(session, owner=owner, viewer_pid=viewer_pid)
        await self._send_state(session)
        if owner and not session.is_terminal() and not session.is_human_turn():
            self._start_advance(session)

    async def _controlled_session(self, message: dict[str, Any]) -> GameSession | None:
        sid = message.get("session_id")
        if not sid:
            await self.websocket.send_json(proto.error("'session_id' required"))
            return None
        session = self.manager.get(sid)
        if self.session is not session or not self.is_owner:
            await self.websocket.send_json(
                proto.error("This connection cannot control that session")
            )
            return None
        revision = message.get("revision")
        if type(revision) is not int or revision != session.revision:
            if revision is None:
                await self.websocket.send_json(
                    proto.error("Refresh the page to update the game protocol")
                )
            await self._send_state(session)
            return None
        return session

    async def _handle_action(self, message: dict[str, Any]) -> None:
        session = await self._controlled_session(message)
        if session is None:
            return
        raw_action = message.get("action")
        if not isinstance(raw_action, dict):
            await self.websocket.send_json(proto.error("'action' must be a dict"))
            return

        record = session.apply_human_action(raw_action)
        await self._broadcast_move(session, record)
        self._start_advance(session)

    async def _handle_undo(self, message: dict[str, Any]) -> None:
        session = await self._controlled_session(message)
        if session is None:
            return
        undone = session.undo_last()
        if undone is None:
            await self.websocket.send_json(proto.error("Nothing to undo"))
            return
        await self._deliver(session, "_send_state")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def disconnect(self) -> None:
        if self.session is not None:
            session = self.session
            session.listeners.discard(self)
            if not session.listeners and not session.closed:
                session.expiry = asyncio.get_running_loop().call_later(
                    self.manager.reconnect_grace, self.manager.remove, session.session_id
                )
        self.session = None

    def _attach(self, session: GameSession, *, owner: bool, viewer_pid: int | None) -> None:
        self.disconnect()
        self.session = session
        self.is_owner = owner
        self.viewer_pid = viewer_pid
        if session.expiry:
            session.expiry.cancel()
            session.expiry = None
        session.listeners.add(self)

    def _start_advance(self, session: GameSession) -> None:
        if session.closed or (
            session.advancement_task is not None and not session.advancement_task.done()
        ):
            return
        session.advancement_task = asyncio.create_task(self._run_until_human_or_terminal(session))

    async def _deliver(self, session: GameSession, method: str, *args: Any) -> None:
        async def deliver(listener: _WebSocketConnection) -> None:
            if listener.session is not session:
                return
            try:
                await getattr(listener, method)(session, *args)
            except Exception:
                if listener.session is session:
                    listener.disconnect()

        await asyncio.gather(*(deliver(listener) for listener in tuple(session.listeners)))

    async def _run_until_human_or_terminal(self, session: GameSession) -> None:
        async def on_move(record: MoveRecord) -> None:
            await self._broadcast_move(session, record)

        async def on_thinking(pid: int, label: str) -> None:
            await self._deliver(
                session,
                "_send_event",
                {
                    "type": proto.MSG_AGENT_THINKING,
                    "session_id": session.session_id,
                    "player_id": pid,
                    "label": label,
                },
            )

        try:
            while not session.closed:
                await session.advance_until_human(
                    on_move=on_move,
                    on_thinking=on_thinking,
                    executor=self.manager.executor,
                )
                if session.closed:
                    return
                if session.is_terminal():
                    await self._deliver(
                        session,
                        "_send_event",
                        {
                            "type": proto.MSG_GAME_OVER,
                            "session_id": session.session_id,
                            "rewards": session.rewards(),
                            "winner": session.winner(),
                        },
                    )
                # A human can act during delivery while this task still owns advancement.
                if session.is_terminal() or session.is_human_turn():
                    return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Session advancement failed")
            await self._deliver(session, "_send_event", proto.error(str(exc)))

    async def _send_event(self, session: GameSession, payload: dict[str, Any]) -> None:
        async with self.send_lock:
            if self.session is session and not session.closed:
                async with asyncio.timeout(self.send_timeout):
                    await self.websocket.send_json(payload)

    async def _broadcast_move(self, session: GameSession, record: MoveRecord) -> None:
        await self._deliver(session, "_send_move", record)
        await self._deliver(session, "_send_state")

    async def _send_move(self, session: GameSession, record: MoveRecord) -> None:
        if record.turn >= len(session.history) or session.history[record.turn] is not record:
            return
        await self._send_event(
            session,
            {
                "type": proto.MSG_ACTION_LOG,
                "session_id": session.session_id,
                "turn": record.turn,
                "player_id": record.player_id,
                "label": session.record_label(record, self.viewer_pid),
                "is_chance": record.is_chance,
            },
        )

    async def _send_state(self, session: GameSession) -> None:
        payload = session.full_state_message(self.viewer_pid)
        payload["type"] = proto.MSG_STATE_UPDATE
        payload["history"] = session.history_payload(self.viewer_pid)
        await self._send_event(session, payload)


# Importable ``app`` for ``uvicorn interface.server:app``.
app = create_app()
