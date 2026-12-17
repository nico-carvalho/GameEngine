"""Socket messages shared with Node tests. Only stable public fields are stored."""

import json

import pytest
from fastapi.testclient import TestClient

from interface.protocol import StateUpdate
from interface.server import create_app
from tests.support.paths import FIXTURES

EXAMPLES = json.loads((FIXTURES / "websocket-v1.json").read_text())


def receive(ws, kind, revision=None):
    for _ in range(24):
        event = ws.receive_json()
        if event["type"] == "error" and kind != "error":
            pytest.fail(event["message"])
        if event["type"] == kind and (revision is None or event["revision"] == revision):
            return event
    pytest.fail(f"missing {kind} at revision {revision}")


def check(name, event):
    expected = EXAMPLES[name]
    if expected["type"] == "state_update":
        assert StateUpdate.__required_keys__ <= event.keys()
        assert type(event["revision"]) is int
        assert event["turn"] == len(event["history"])
        assert event["render_data"]["type"] == event["game"]
        assert "owner_token" not in event
    for key, value in expected.items():
        assert type(event[key]) is type(value)
        assert event[key] == value


def create(ws, game):
    assert ws.receive_json()["type"] == "hello"
    ws.send_json(
        {
            "type": "create_game",
            "game": game,
            "players": ["human", "human"],
            "seed": 19,
            "future_option": True,
        }
    )
    created = receive(ws, "game_created")
    assert isinstance(created["owner_token"], str) and created["owner_token"]
    return created["session_id"]


def test_owner_spectator_and_terminal_examples():
    with TestClient(create_app()) as client, client.websocket_connect("/ws") as owner:
        sid = create(owner, "four_in_a_row")
        check("owner", receive(owner, "state_update", 0))
        with client.websocket_connect("/ws") as guest:
            guest.receive_json()
            guest.send_json({"type": "subscribe", "session_id": sid, "viewer_pid": 0})
            check("spectator", receive(guest, "state_update"))
            guest.send_json({"type": "undo", "session_id": sid, "revision": 0})
            check("error", receive(guest, "error"))
        for revision in range(7):
            owner.send_json(
                {
                    "type": "action",
                    "session_id": sid,
                    "revision": revision,
                    "action": {"kind": "DROP", "column": revision % 2},
                }
            )
            state = receive(owner, "state_update", revision + 1)
            assert state["session_id"] == sid
        check("terminal", state)
        check("over", receive(owner, "game_over"))


def test_real_chance_example_and_private_history():
    with TestClient(create_app()) as client, client.websocket_connect("/ws") as ws:
        sid = create(ws, "schotten_totten")
        state = receive(ws, "state_update", 0)
        for revision, kind in enumerate(("PLAY", "PASS_CLAIM")):
            action = next(a["raw"] for a in state["legal_actions"] if a["raw"]["kind"] == kind)
            ws.send_json(
                {"type": "action", "session_id": sid, "revision": revision, "action": action}
            )
            state = receive(ws, "state_update", revision + 1)
        check("chance", state)
        assert receive(ws, "state_update", 3)["history"][-1]["label"] == "Private draw"


def test_invalid_envelopes_do_not_break_connection_or_advance_revision():
    with TestClient(create_app()) as client, client.websocket_connect("/ws") as ws:
        sid = create(ws, "four_in_a_row")
        receive(ws, "state_update", 0)
        for bad in [
            None,
            [],
            {"type": 1},
            {"type": "replay_step"},
            {"type": "create_game", "players": [{}]},
            {"type": "create_game", "players": ["human"], "game": "solitaire", "seed": False},
            {"type": "subscribe", "session_id": sid, "owner_token": []},
            {"type": "action", "session_id": sid, "revision": 0, "action": []},
        ]:
            ws.send_json(bad)
            assert receive(ws, "error")["message"]
        for stale in (False, 1, "0"):
            ws.send_json(
                {
                    "type": "action",
                    "session_id": sid,
                    "revision": stale,
                    "action": {"kind": "DROP", "column": 2},
                }
            )
            check("owner", receive(ws, "state_update"))
        ws.send_json({"type": "detach"})
        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}
