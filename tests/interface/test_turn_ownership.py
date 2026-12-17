"""Regression coverage from tests/test_remediation_ui.py at 11ff0c4."""

import asyncio

import pytest

from interface.game_manager import GameManager
from interface.game_session import build_session
from interface.server import _WebSocketConnection
from tests.support.sessions import Socket


@pytest.mark.parametrize("invalidate", ["undo", "double_undo", "close"])
def test_thinking_callback_cannot_transfer_ai_turn_ownership(invalidate):
    async def run():
        session = build_session("four_in_a_row", ["human", "random"], seed=19)
        session.apply_human_action({"column": 3})
        entered, release = asyncio.Event(), asyncio.Event()
        moves = []

        async def thinking(*_):
            entered.set()
            await release.wait()

        async def moved(record):
            moves.append(record)

        task = asyncio.create_task(session.advance_until_human(on_thinking=thinking, on_move=moved))
        await asyncio.wait_for(entered.wait(), 3)
        if invalidate == "close":
            session.closed = True
            session.revision += 1
        else:
            session.undo_last()
            if invalidate == "double_undo":
                session.undo_last()
        expected = (session.game.state_key(session.state), session.revision, list(session.history))
        release.set()
        await task
        assert (
            session.game.state_key(session.state),
            session.revision,
            session.history,
        ) == expected
        assert moves == []
        if invalidate != "close":
            session.apply_human_action({"column": 2})
            assert session.history[-1].player_id == 0

    asyncio.run(run())


def test_browser_seed_reproduces_raw_and_wrapper_streams():
    async def opening():
        session = build_session("four_in_a_row", ["random", "human"], seed=19)
        await session.advance_until_human()
        return session.history[0].action

    assert len({asyncio.run(opening()) for _ in range(24)}) == 1
    sessions = [build_session("odin", ["random", "random"], seed=19) for _ in range(2)]
    streams = []
    for session in sessions:
        streams.append(
            [
                state
                for agent in session.agents
                for state in (agent._rng.getstate(), agent.inner._rng.getstate())
            ]
        )
    assert streams[0] == streams[1]
    assert len({repr(state) for state in streams[0]}) == 4


@pytest.mark.slow
def test_human_move_during_final_state_delivery_still_starts_ai():
    async def run():
        manager = GameManager()
        entered, release = asyncio.Event(), asyncio.Event()

        class SlowSocket(Socket):
            async def send_json(self, payload):
                await super().send_json(payload)
                if payload["type"] == "state_update" and payload["turn"] == 1:
                    entered.set()
                    await release.wait()

        owner = _WebSocketConnection(manager, SlowSocket())
        try:
            await owner._handle_create({"game": "four_in_a_row", "players": ["random", "human"]})
            session = owner.session
            await asyncio.wait_for(entered.wait(), 3)
            await owner._handle_action(
                {
                    "session_id": session.session_id,
                    "revision": session.revision,
                    "action": {"column": 3},
                }
            )
            release.set()
            await asyncio.wait_for(session.advancement_task, 3)
            assert len(session.history) == 3 and session.is_human_turn()
        finally:
            release.set()
            manager.shutdown()

    asyncio.run(run())


def test_two_owners_cannot_replay_action_or_undo():
    async def run():
        manager = GameManager()
        s = manager.create_session("four_in_a_row", ["human", "human"])
        owners = [_WebSocketConnection(manager, Socket()) for _ in range(2)]
        for owner in owners:
            owner._attach(s, owner=True, viewer_pid=None)
        msg = dict(session_id=s.session_id, revision=s.revision, action={"column": 3})
        await asyncio.gather(*(o._handle_action(msg) for o in owners))
        assert len(s.history) == 1
        await owners[1]._handle_undo(dict(msg, revision=s.revision))
        await owners[0]._handle_action(msg)
        assert not s.history
        assert owners[0].websocket.messages[-1]["revision"] == s.revision
        await owners[0]._handle_action(dict(msg, revision=s.revision))
        assert len(s.history) == 1
        manager.shutdown()

    asyncio.run(run())
