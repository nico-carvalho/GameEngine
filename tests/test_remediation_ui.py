"""Deterministic concurrency, visibility and takeback regressions."""

import asyncio
import threading

import pytest

from interface.game_manager import GameManager
from interface.game_session import build_session
from interface.server import _WebSocketConnection


class Socket:
    def __init__(self):
        self.messages = []

    async def send_json(self, payload):
        self.messages.append(payload)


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


class BlockingAgent:
    def __init__(self, loop):
        self.loop = loop
        self.started = asyncio.Event()
        self.release = threading.Event()
        self.busy = False
        self.calls = 0
        self.resets = 0

    def select_action(self, game, state):
        assert not self.busy
        self.busy = True
        self.calls += 1
        action = game.legal_actions(state)[0]
        game.apply_action(state, action)  # Deliberately dirty the worker clone.
        self.loop.call_soon_threadsafe(self.started.set)
        try:
            assert self.release.wait(5), "test failed to release worker"
            return action
        finally:
            self.busy = False

    def reset(self):
        assert not self.busy, "reset raced with worker"
        self.resets += 1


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


@pytest.mark.parametrize("game", ["odin", "schotten_totten"])
def test_private_chance_labels_are_redacted_in_live_and_history_payloads(game):
    from interface.game_session import MoveRecord

    session = build_session(game, ["human", "human"], seed=9)
    record = MoveRecord(0, -1, ("DRAW", "private card"), "DRAW private card", is_chance=True)
    session.history.append(record)
    assert "private card" not in session.record_label(record, -1)
    assert "private card" not in str(session.history_payload(-1))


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
