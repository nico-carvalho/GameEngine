"""Controllable worker and socket doubles for session tests."""

import asyncio
import threading


class Socket:
    def __init__(self):
        self.messages = []

    async def send_json(self, payload):
        self.messages.append(payload)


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
