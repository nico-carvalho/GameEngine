"""Regression coverage from tests/test_remediation_ui.py at 11ff0c4."""

import asyncio

import pytest

from interface.game_manager import GameManager
from interface.game_session import build_session
from interface.server import _WebSocketConnection
from tests.support.sessions import BlockingAgent, Socket


def test_late_event_cannot_reach_connection_after_session_switch():
    async def run():
        manager = GameManager()
        connection = _WebSocketConnection(manager, Socket())
        try:
            old = manager.create_session("odin", ["human", "human"], seed=1)
            new = manager.create_session("four_in_a_row", ["human", "human"], seed=1)
            connection._attach(old, owner=False, viewer_pid=-1)
            connection._attach(new, owner=True, viewer_pid=None)
            # An earlier broadcast can still hold this listener across an awaited send.
            await connection._send_state(old)
            assert connection.websocket.messages == []
            await connection._send_state(new)
            assert connection.websocket.messages[-1]["session_id"] == new.session_id
        finally:
            manager.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("game", ["odin", "schotten_totten"])
def test_spectator_cannot_see_private_actions_or_take_control(game):
    async def run():
        manager = GameManager()
        owner = _WebSocketConnection(manager, Socket())
        stranger = _WebSocketConnection(manager, Socket())
        await owner._handle_create({"game": game, "players": ["human", "human"], "seed": 4})
        session = owner.session
        await session.advancement_task
        original_viewer = session.viewer_pid
        await stranger._handle_subscribe({"session_id": session.session_id, "viewer_pid": 1})
        message = stranger.websocket.messages[-1]
        assert message["legal_actions"] == []
        assert message["action_schema"] == {"type": "none"}
        assert message["is_human_turn"] is False
        if game == "odin":
            assert all("cards" not in hand for hand in message["render_data"]["hands"])
        else:
            assert message["render_data"]["hand"] == []
        assert session.viewer_pid == original_viewer
        await stranger._handle_undo({"session_id": session.session_id})
        assert stranger.websocket.messages[-1]["type"] == "error"
        manager.shutdown()

    asyncio.run(run())


def test_disconnect_does_not_abandon_advancement_and_reconnect_receives_updates():
    async def run():
        manager = GameManager()
        owner = _WebSocketConnection(manager, Socket())
        await owner._handle_create({"game": "four_in_a_row", "players": ["human", "random"]})
        session = owner.session
        await session.advancement_task
        agent = BlockingAgent(asyncio.get_running_loop())
        session.agents[1] = agent
        await owner._handle_action(
            {
                "session_id": session.session_id,
                "revision": session.revision,
                "action": {"column": 3},
            }
        )
        try:
            await asyncio.wait_for(agent.started.wait(), 3)
            owner.disconnect()
            reconnect = _WebSocketConnection(manager, Socket())
            await reconnect._handle_subscribe(
                {"session_id": session.session_id, "owner_token": session.owner_token}
            )
            agent.release.set()
            await session.advancement_task
            assert reconnect.is_owner
            assert reconnect.websocket.messages[-1]["turn"] == 2
            assert reconnect.websocket.messages[-1]["is_human_turn"]
        finally:
            agent.release.set()
            manager.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("game", ["odin", "schotten_totten"])
def test_private_chance_labels_are_redacted_in_live_and_history_payloads(game):
    from interface.game_session import MoveRecord

    session = build_session(game, ["human", "human"], seed=9)
    record = MoveRecord(0, -1, ("DRAW", "private card"), "DRAW private card", is_chance=True)
    session.history.append(record)
    assert "private card" not in session.record_label(record, -1)
    assert "private card" not in str(session.history_payload(-1))
