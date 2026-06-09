"""
WebSocket message protocol for the visual interface.

All client↔server communication uses small JSON envelopes. This module
defines the message ``type`` constants so both the Python session code
and the JavaScript client agree on the schema.

Client → Server:
    create_game   : {type, game, players, seed?, game_options?}
    action        : {type, session_id, action: {...}}
    replay_step   : {type, session_id, direction: "forward"|"back"}
    undo          : {type, session_id}
    subscribe     : {type, session_id, viewer_pid}
    list_games    : {type}
    ping          : {type}

Server → Client:
    hello         : {type, games: [...], agents: [...]}
    game_created  : {type, session_id, game, num_players, viewer_pid}
    state_update  : {type, session_id, render_data, legal_actions,
                     current_player, viewer_pid, action_schema,
                     is_terminal, rewards?, turn, chance_pending}
    action_log    : {type, session_id, player_id, label, turn}
    agent_thinking: {type, session_id, player_id, label}
    game_over     : {type, session_id, rewards, winner}
    error         : {type, message, detail?}
    pong          : {type}
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Client → Server message types
# ---------------------------------------------------------------------------

MSG_CREATE_GAME = "create_game"
MSG_ACTION = "action"
MSG_REPLAY_STEP = "replay_step"
MSG_UNDO = "undo"
MSG_SUBSCRIBE = "subscribe"
MSG_LIST_GAMES = "list_games"
MSG_PING = "ping"


# ---------------------------------------------------------------------------
# Server → Client message types
# ---------------------------------------------------------------------------

MSG_HELLO = "hello"
MSG_GAME_CREATED = "game_created"
MSG_STATE_UPDATE = "state_update"
MSG_ACTION_LOG = "action_log"
MSG_AGENT_THINKING = "agent_thinking"
MSG_GAME_OVER = "game_over"
MSG_ERROR = "error"
MSG_PONG = "pong"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def error(message: str, **detail) -> dict:
    """Build a standard error envelope."""
    env = {"type": MSG_ERROR, "message": message}
    if detail:
        env["detail"] = detail
    return env


__all__ = [
    "MSG_CREATE_GAME",
    "MSG_ACTION",
    "MSG_REPLAY_STEP",
    "MSG_UNDO",
    "MSG_SUBSCRIBE",
    "MSG_LIST_GAMES",
    "MSG_PING",
    "MSG_HELLO",
    "MSG_GAME_CREATED",
    "MSG_STATE_UPDATE",
    "MSG_ACTION_LOG",
    "MSG_AGENT_THINKING",
    "MSG_GAME_OVER",
    "MSG_ERROR",
    "MSG_PONG",
    "error",
]
