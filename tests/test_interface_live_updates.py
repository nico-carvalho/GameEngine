"""Web UI protocol regression tests."""

from __future__ import annotations

import asyncio
import warnings

import pytest
from fastapi.testclient import TestClient

from interface import protocol as proto
from interface.game_manager import GameManager

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from interface.server import _WebSocketConnection
    from interface.server import app as interface_app


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent = []

    async def send_json(self, payload):
        self.sent.append(payload)


def test_real_websocket_hello_imports_every_registered_game():
    """Exercise the exact startup path used by the browser game shell."""
    with TestClient(interface_app) as client:
        with client.websocket_connect("/ws") as websocket:
            hello = websocket.receive_json()

    assert hello["type"] == proto.MSG_HELLO
    assert "checkers" in {game["key"] for game in hello["games"]}


def test_agent_vs_agent_create_streams_state_updates_before_game_over():
    async def run():
        manager = GameManager()
        websocket = _FakeWebSocket()
        conn = _WebSocketConnection(manager, websocket)
        await conn._handle_create(
            {
                "type": proto.MSG_CREATE_GAME,
                "game": "four_in_a_row",
                "players": ["random", "random"],
                "seed": 7,
            }
        )
        await conn.session.advancement_task
        manager.shutdown()
        return websocket.sent

    sent = asyncio.run(run())
    message_types = [msg["type"] for msg in sent]
    game_over_idx = message_types.index(proto.MSG_GAME_OVER)
    state_update_indices = [
        i for i, mtype in enumerate(message_types) if mtype == proto.MSG_STATE_UPDATE
    ]

    assert len(state_update_indices) > 1
    assert any(i < game_over_idx for i in state_update_indices)
    assert proto.MSG_ACTION_LOG in message_types


@pytest.mark.parametrize("game", ["odin", "schotten_totten", "solitaire"])
def test_real_socket_spectator_privacy_and_owner_reconnect(game):
    from interface.server import create_app

    def state_message(socket):
        for _ in range(300):
            message = socket.receive_json()
            if message["type"] == proto.MSG_STATE_UPDATE and not message["is_chance"]:
                return message
        raise AssertionError("No stable state received")

    def error_message(socket):
        for _ in range(300):
            message = socket.receive_json()
            if message["type"] == proto.MSG_ERROR:
                return message
            if message["type"] == proto.MSG_STATE_UPDATE:
                assert message["viewer_pid"] == -1
                assert not message["legal_actions"]
        raise AssertionError("Unauthorized request was not rejected")

    app = create_app()
    players = ["human"] if game == "solitaire" else ["human", "human"]
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as owner:
            owner.receive_json()
            owner.send_json({"type": "create_game", "game": game, "players": players, "seed": 42})
            created = owner.receive_json()
            session_id, token = created["session_id"], created["owner_token"]
            state = state_message(owner)
            assert state["is_human_turn"]
        with client.websocket_connect("/ws") as spectator:
            spectator.receive_json()
            spectator.send_json({"type": "subscribe", "session_id": session_id, "viewer_pid": 0})
            public = state_message(spectator)
            assert public["viewer_pid"] == -1
            assert public["legal_actions"] == []
            assert public["action_schema"] == {"type": "none"}
            assert not public["is_human_turn"]
            assert "owner_token" not in public
            if game == "odin":
                assert all("cards" not in hand for hand in public["render_data"]["hands"])
            elif game == "schotten_totten":
                assert public["render_data"]["hand"] == []
            else:
                assert all(
                    entry["card"] is None
                    for column in public["render_data"]["tableau"]
                    for entry in column
                    if not entry["face_up"]
                )
            spectator.send_json({"type": "action", "session_id": session_id, "action": {}})
            error_message(spectator)
            spectator.send_json({"type": "undo", "session_id": session_id})
            error_message(spectator)
        with client.websocket_connect("/ws") as reconnect:
            reconnect.receive_json()
            reconnect.send_json(
                {"type": "subscribe", "session_id": session_id, "owner_token": token}
            )
            resumed = state_message(reconnect)
            assert resumed["is_human_turn"]
            assert resumed["legal_actions"] == state["legal_actions"]
            assert resumed["render_data"] == state["render_data"]


def test_slow_atlas_read_allows_socket_heartbeat(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from interface.server import create_app
    from strategy.service import StrategyCatalog

    entered, release = Event(), Event()

    def slow(*args, **kwargs):
        entered.set()
        return {"heartbeat": release.wait(2)}

    monkeypatch.setattr(StrategyCatalog, "get_run", slow)
    with (
        TestClient(create_app()) as client,
        client.websocket_connect("/ws") as ws,
        ThreadPoolExecutor(1) as pool,
    ):
        ws.receive_json()
        pending = pool.submit(client.get, "/api/strategy/runs/test?model=heuristic")
        assert entered.wait(4)
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
        release.set()
        assert pending.result().json()["heartbeat"]
