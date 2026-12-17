"""Regression coverage from tests/test_remediation_ui.py at 11ff0c4."""

import asyncio

import pytest

from interface.game_manager import GameManager
from interface.game_session import build_session
from interface.server import _WebSocketConnection
from tests.support.sessions import Socket


def test_session_step_limit_allows_exactly_enough_moves():
    async def run():
        session = build_session("four_in_a_row", ["random", "human"], seed=2)
        with pytest.raises(RuntimeError, match="step limit"):
            await session.advance_until_human(max_steps=0)
        await session.advance_until_human(max_steps=1)
        assert session.is_human_turn() and len(session.history) == 1
        await session.advance_until_human(max_steps=0)

    asyncio.run(run())


def test_subscribing_to_completed_game_does_not_repeat_game_over():
    async def run():
        manager = GameManager()
        owner = _WebSocketConnection(manager, Socket())
        spectator = _WebSocketConnection(manager, Socket())
        try:
            await owner._handle_create(
                {"game": "four_in_a_row", "players": ["random", "random"], "seed": 3}
            )
            session = owner.session
            await session.advancement_task
            await spectator._handle_subscribe({"session_id": session.session_id})
            await session.advancement_task
            events = [msg["type"] for msg in owner.websocket.messages]
            assert events.count("game_over") == 1
            assert events.count("state_update") == len(session.history) + 1
            assert spectator.websocket.messages[0]["is_terminal"]
        finally:
            manager.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("expire", [False, True])
def test_removed_or_expired_session_invalidates_in_flight_results(expire):
    from interface.game_manager import GameManager

    manager = GameManager()
    session = manager.create_session("four_in_a_row", ["human", "human"], seed=1)
    revision = session.revision
    try:
        if expire:
            session.created_at = 0
            assert manager.gc_older_than(1) == 1
        else:
            manager.remove(session.session_id)
        assert session.closed
        assert session.revision == revision + 1
        assert not manager.active_sessions()
    finally:
        manager.shutdown()


def test_orphan_grace_and_reconnect():
    async def run():
        m = GameManager()
        m.reconnect_grace = 0.01
        s = m.create_session("four_in_a_row", ["human", "human"])
        owner = _WebSocketConnection(m, Socket())
        for _ in range(2):
            owner._attach(s, owner=True, viewer_pid=None)
            await asyncio.sleep(0.025)
            assert m.get(s.session_id) is s
            owner.disconnect()
        await asyncio.sleep(0.025)
        assert s.closed and not m.active_sessions()
        m.shutdown()

    asyncio.run(run())


def test_blocked_listener_detaches():
    class Blocked(Socket):
        async def send_json(self, payload):
            await asyncio.Event().wait()

    async def run():
        m = GameManager()
        s = m.create_session("four_in_a_row", ["human", "human"])
        owner = _WebSocketConnection(m, Socket())
        viewer = _WebSocketConnection(m, Blocked())
        owner._attach(s, owner=True, viewer_pid=None)
        viewer._attach(s, owner=False, viewer_pid=-1)
        viewer.send_timeout = 0.02
        await asyncio.wait_for(owner._deliver(s, "_send_state"), 0.25)
        assert viewer.session is None and owner.websocket.messages
        m.shutdown()

    asyncio.run(run())
