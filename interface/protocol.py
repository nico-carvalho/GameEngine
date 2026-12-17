"""Browser WebSocket protocol. Extra fields are allowed for forward compatibility.

Client requests
    create_game {game, players, seed?, game_options?}
    action {session_id, revision, action}, undo {session_id, revision}
    subscribe {session_id, owner_token?, viewer_pid?}, detach, list_games, ping

Server events
    hello {games, agents}, game_created {session_id, owner_token, game,
        num_players, viewer_pid, seed, agents}
    state_update {session_id, game, render_data, action_schema, legal_actions,
        current_player, viewer_pid, is_terminal, is_chance, is_human_turn, turn,
        revision, agents, rewards, winner, num_players, seed_derivation, history}
    action_log {session_id, player_id, label, turn, is_chance}
    agent_thinking {session_id, player_id, label}
    game_over {session_id, rewards, winner}, error {message, detail?}, pong

Only the creator receives the owner token. A subscription without a matching
token is read-only. Revision advances even when undo reduces the turn count.
"""

from typing import Any, Final, Literal, NotRequired, TypedDict, cast

from interface.render_types import RenderData

# ---------------------------------------------------------------------------
# Client → Server message types
# ---------------------------------------------------------------------------

MSG_CREATE_GAME: Final = "create_game"
MSG_ACTION: Final = "action"
MSG_DETACH: Final = "detach"
MSG_REPLAY_STEP = "replay_step"  # Legacy import only. No server handler.
MSG_UNDO: Final = "undo"
MSG_SUBSCRIBE: Final = "subscribe"
MSG_LIST_GAMES: Final = "list_games"
MSG_PING: Final = "ping"


# ---------------------------------------------------------------------------
# Server → Client message types
# ---------------------------------------------------------------------------

MSG_HELLO: Final = "hello"
MSG_GAME_CREATED: Final = "game_created"
MSG_STATE_UPDATE: Final = "state_update"
MSG_ACTION_LOG: Final = "action_log"
MSG_AGENT_THINKING: Final = "agent_thinking"
MSG_GAME_OVER: Final = "game_over"
MSG_ERROR: Final = "error"
MSG_PONG: Final = "pong"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class CreateRequest(TypedDict):
    type: Literal["create_game"]
    game: str
    players: list[str]
    seed: NotRequired[int | None]
    game_options: NotRequired[dict[str, Any]]


class SubscribeRequest(TypedDict):
    type: Literal["subscribe"]
    session_id: str
    owner_token: NotRequired[str | None]
    viewer_pid: NotRequired[int | None]


class ControlRequest(TypedDict):
    type: Literal["action", "undo"]
    session_id: str
    # The session checks ownership before validating the revision or move.
    # Stale and missing revisions must trigger a fresh state, not just an error.
    revision: NotRequired[object]
    action: NotRequired[object]


class SimpleRequest(TypedDict):
    type: Literal["list_games", "ping", "detach"]


ClientRequest = CreateRequest | SubscribeRequest | ControlRequest | SimpleRequest


class Hello(TypedDict):
    type: Literal["hello"]
    games: list[dict[str, Any]]
    agents: list[dict[str, Any]]


class Pong(TypedDict):
    type: Literal["pong"]


class StateBody(TypedDict):
    session_id: str
    revision: int
    turn: int
    game: str
    viewer_pid: int
    is_chance: bool
    is_terminal: bool
    is_human_turn: bool
    current_player: int | None
    render_data: RenderData
    action_schema: dict[str, Any]
    legal_actions: list[dict[str, Any]]
    winner: int | None
    rewards: dict[int, float] | None
    num_players: int
    agents: list[str]
    seed_derivation: str


class StateUpdate(StateBody):
    type: Literal["state_update"]
    history: list[dict[str, Any]]


class GameCreated(TypedDict):
    type: Literal["game_created"]
    owner_token: str
    session_id: str
    game: str
    num_players: int
    viewer_pid: int
    seed: int
    agents: list[str]


class ActionLog(TypedDict):
    type: Literal["action_log"]
    session_id: str
    player_id: int
    turn: int
    label: str
    is_chance: bool


class GameOver(TypedDict):
    type: Literal["game_over"]
    session_id: str
    rewards: dict[int, float] | None
    winner: int | None


class AgentThinking(TypedDict):
    type: Literal["agent_thinking"]
    session_id: str
    player_id: int
    label: str


class ErrorMessage(TypedDict):
    type: Literal["error"]
    message: str
    detail: NotRequired[dict[str, Any]]


SessionEvent = StateUpdate | ActionLog | ErrorMessage | GameOver | AgentThinking


def validate_request(message: object) -> ClientRequest:
    """Check incoming envelopes. Session ownership and stale revisions need live state."""
    if not isinstance(message, dict) or not isinstance(message.get("type"), str):
        raise ValueError("Expected a JSON object with a string type")
    kind = message["type"]
    if kind == MSG_CREATE_GAME:
        players = message.get("players")
        if (
            not isinstance(players, list)
            or not players
            or not all(isinstance(player, str) and player for player in players)
        ):
            raise ValueError("'players' must be a non-empty list of agent names")
        if not isinstance(message.get("game"), str) or not message["game"]:
            raise ValueError("'game' is required")
        if message.get("seed") is not None and type(message["seed"]) is not int:
            raise ValueError("'seed' must be an integer or null")
        if not isinstance(message.get("game_options", {}), dict):
            raise ValueError("'game_options' must be an object")
    if kind in (MSG_SUBSCRIBE, MSG_ACTION, MSG_UNDO) and (
        not isinstance(message.get("session_id"), str) or not message["session_id"]
    ):
        raise ValueError("'session_id' required")
    if kind == MSG_SUBSCRIBE:
        token = message.get("owner_token")
        if token is not None and (not isinstance(token, str) or not token.isascii()):
            raise ValueError("Invalid owner token")
        if message.get("viewer_pid") is not None and type(message["viewer_pid"]) is not int:
            raise ValueError("'viewer_pid' must be an integer or null")
    if kind not in (
        MSG_CREATE_GAME,
        MSG_SUBSCRIBE,
        MSG_ACTION,
        MSG_UNDO,
        MSG_LIST_GAMES,
        MSG_PING,
        MSG_DETACH,
    ):
        raise ValueError(f"Unknown message type: {kind!r}")
    return cast(ClientRequest, message)


def error(message: str, **detail: Any) -> ErrorMessage:
    """Build a standard error envelope."""
    env: ErrorMessage = {"type": MSG_ERROR, "message": message}
    if detail:
        env["detail"] = detail
    return env


__all__ = [
    "ClientRequest",
    "CreateRequest",
    "SubscribeRequest",
    "ControlRequest",
    "SimpleRequest",
    "Hello",
    "Pong",
    "StateBody",
    "StateUpdate",
    "SessionEvent",
    "GameCreated",
    "GameOver",
    "ActionLog",
    "AgentThinking",
    "ErrorMessage",
    "MSG_CREATE_GAME",
    "MSG_ACTION",
    "MSG_REPLAY_STEP",
    "MSG_DETACH",
    "validate_request",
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
