"""Regression coverage from tests/test_remediation_ui.py at 11ff0c4."""

import asyncio

import pytest

from interface.game_manager import GameManager
from interface.game_session import build_session
from interface.server import _WebSocketConnection
from tests.support.sessions import BlockingAgent, Socket


def test_move_delivery_rechecks_history_after_undo():
    async def run():
        manager = GameManager()
        socket = Socket()
        connection = _WebSocketConnection(manager, socket)
        session = manager.create_session("four_in_a_row", ["human", "human"], seed=19)
        try:
            record = session.apply_human_action({"column": 3})
            session.undo_last()
            await connection._send_move(session, record)
            assert socket.messages == []
        finally:
            manager.shutdown()

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True])
def test_undo_during_search_discards_stale_clone_and_preserves_agent_ownership(cancel):
    async def run():
        manager = GameManager()
        session = manager.create_session("four_in_a_row", ["human", "random"], seed=1)
        agent = BlockingAgent(asyncio.get_running_loop())
        session.agents[1] = agent
        session.apply_human_action({"column": 3})
        authoritative = session.game.state_key(session.state)
        first = asyncio.create_task(session.advance_until_human(executor=manager.executor))
        try:
            await asyncio.wait_for(agent.started.wait(), 3)
            assert session.game.state_key(session.state) == authoritative
            session.undo_last()
            assert session.is_human_turn() and len(session.history) == 0
            restored = (session.game.state_key(session.state), session.revision)
            if cancel:
                first.cancel()
            second = asyncio.create_task(session.advance_until_human(executor=manager.executor))
            agent.release.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await first
            else:
                await first
            await second
            assert agent.calls == 1 and agent.resets == 1
            assert session.is_human_turn() and len(session.history) == 0
            assert (session.game.state_key(session.state), session.revision) == restored
            session.apply_human_action({"column": 2})
            await session.advance_until_human(executor=manager.executor)
            assert len(session.history) == 2 and session.is_human_turn()
        finally:
            agent.release.set()
            manager.shutdown()

    asyncio.run(run())


def test_human_ai_undo_returns_to_previous_human_decision():
    async def run():
        session = build_session("four_in_a_row", ["human", "random"], seed=2)
        initial = session.game.state_key(session.state)
        session.apply_human_action({"column": 3})
        await session.advance_until_human()
        assert len(session.history) == 2
        session.undo_last()
        assert session.is_human_turn()
        assert session.game.state_key(session.state) == initial

    asyncio.run(run())


def test_undo_before_first_human_move_keeps_ai_opening_playable():
    async def run():
        manager = GameManager()
        owner = _WebSocketConnection(manager, Socket())
        try:
            await owner._handle_create(
                {"game": "four_in_a_row", "players": ["random", "human"], "seed": 7}
            )
            session = owner.session
            await session.advancement_task
            opening = session.game.state_key(session.state)
            revision = session.revision
            await owner._handle_undo(
                {"session_id": session.session_id, "revision": session.revision}
            )
            assert session.is_human_turn()
            assert session.game.state_key(session.state) == opening
            assert session.revision == revision
            assert owner.websocket.messages[-1]["type"] == "error"
            await owner._handle_action(
                {
                    "session_id": session.session_id,
                    "revision": session.revision,
                    "action": {"column": 3},
                }
            )
            await session.advancement_task
            assert len(session.history) == 3 and session.is_human_turn()
        finally:
            manager.shutdown()

    asyncio.run(run())
