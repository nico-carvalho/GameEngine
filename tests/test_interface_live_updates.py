"""Web UI protocol regression tests."""

from __future__ import annotations

import asyncio
import warnings

from interface import protocol as proto
from interface.game_manager import GameManager

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from interface.server import _WebSocketConnection


class _FakeWebSocket:
    def __init__(self) -> None:
        self.sent = []

    async def send_json(self, payload):
        self.sent.append(payload)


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
