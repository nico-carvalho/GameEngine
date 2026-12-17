"""Regression coverage from tests/test_remediation_ui.py at 11ff0c4."""

import asyncio

import pytest

from interface.game_manager import GameManager
from interface.server import _WebSocketConnection
from tests.support.sessions import BlockingAgent, Socket


@pytest.mark.parametrize("close", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_invalidated_executor_result_or_failure_never_publishes(close, failure):
    async def run():
        manager = GameManager()
        session = manager.create_session("four_in_a_row", ["human", "random"], seed=19)

        class Worker(BlockingAgent):
            def select_action(self, game, state):
                action = super().select_action(game, state)
                if failure:
                    raise RuntimeError("obsolete failure")
                return action

        agent = Worker(asyncio.get_running_loop())
        session.agents[1] = agent
        session.apply_human_action({"column": 3})
        socket = Socket()
        connection = _WebSocketConnection(manager, socket)

        async def moved(record):
            await connection._send_move(session, record)

        task = asyncio.create_task(
            session.advance_until_human(executor=manager.executor, on_move=moved)
        )
        try:
            await asyncio.wait_for(agent.started.wait(), 3)
            if close:
                manager.remove(session.session_id)
            else:
                session.undo_last()
            expected = (
                session.game.state_key(session.state),
                session.revision,
                list(session.history),
            )
            agent.release.set()
            await task
            assert (
                session.game.state_key(session.state),
                session.revision,
                session.history,
            ) == expected
            assert socket.messages == []
            if not close:
                session.apply_human_action({"column": 2})
                assert session.history[-1].player_id == 0
        finally:
            agent.release.set()
            manager.shutdown()

    asyncio.run(run())


def test_worker_exception_does_not_publish_clone_or_poison_next_search():
    async def run():
        manager = GameManager()
        session = manager.create_session("four_in_a_row", ["random", "human"])

        class FailingOnce(BlockingAgent):
            def select_action(self, game, state):
                action = super().select_action(game, state)
                if self.calls == 1:
                    raise RuntimeError("worker failure")
                return action

        agent = FailingOnce(asyncio.get_running_loop())
        agent.release.set()
        session.agents[0] = agent
        initial = session.game.state_key(session.state)
        try:
            with pytest.raises(RuntimeError, match="worker failure"):
                await session.advance_until_human(executor=manager.executor)
            assert session.game.state_key(session.state) == initial
            await session.advance_until_human(executor=manager.executor)
            assert agent.calls == 2 and agent.resets == 1
            assert len(session.history) == 1 and session.is_human_turn()
        finally:
            manager.shutdown()

    asyncio.run(run())


def test_shutdown_cancels_queued_work_and_waits_for_running_worker_without_publish():
    async def run():
        manager = GameManager(max_workers=1)
        sessions = [manager.create_session("four_in_a_row", ["random", "human"]) for _ in range(2)]
        agents = [BlockingAgent(asyncio.get_running_loop()) for _ in sessions]
        for session, agent in zip(sessions, agents, strict=True):
            session.agents[0] = agent
        queued = asyncio.Event()

        async def thinking(*_):
            queued.set()

        sessions[0].advancement_task = asyncio.create_task(
            sessions[0].advance_until_human(executor=manager.executor)
        )
        try:
            await asyncio.wait_for(agents[0].started.wait(), 3)
            sessions[1].advancement_task = asyncio.create_task(
                sessions[1].advance_until_human(executor=manager.executor, on_thinking=thinking)
            )
            await asyncio.wait_for(queued.wait(), 3)
            manager.shutdown()
            agents[0].release.set()
            await asyncio.gather(
                *(session.advancement_task for session in sessions), return_exceptions=True
            )
            assert agents[1].calls == 0
            assert all(not session.history for session in sessions)
            assert not agents[0].busy
        finally:
            for agent in agents:
                agent.release.set()
            manager.shutdown()

    asyncio.run(run())
