"""
GameSession: per-match state machine for the visual interface.

Wraps the framework's ``Environment`` loop into an async-friendly object
that drives the WebSocket protocol. The session owns:

* the game + its state (incl. chance RNG),
* the per-seat agents (some may be ``None`` for human players),
* the full move history so the client can replay / undo,
* the view adapter used to project state → render_data.

The shell calls :meth:`advance_until_human` whenever it needs to run the
game up to the next human input or terminal, and :meth:`apply_human_action`
to submit a human's chosen action.

Parallelism note: agent ``select_action`` is run inside an asyncio
executor so slow AI opponents (MCTS) never block the WebSocket loop.
"""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from agents.base import Agent
from agents.determinization import wrap_if_imperfect
from engine.environment import winner_from_rewards
from engine.game import Game
from engine.seeds import call_seeded_factory, derive_seed
from interface.registry import (
    AgentSpec,
    GameSpec,
    get_agent_spec,
    get_game_spec,
    random_seed,
)
from interface.view_adapter import GameViewAdapter

#: Default determinization ensemble size for imperfect-information games.
#: See README § "Imperfect-Information Policy". Overridable per-session.
DEFAULT_PIMC_WORLDS = 20
BROWSER_SEED_VERSION = "browser.v1"
PIMC_WORLDS_BY_GAME = {
    # Solitaire has one player and a large hidden stock/tableau space. A small
    # PIMC ensemble still prevents exact hidden-state cheating while keeping
    # interactive MCTS and AlphaBeta latency usable in the browser.
    "solitaire": 4,
    "solitaire_legacy": 4,
}


@dataclass
class MoveRecord:
    """A single applied action (agent move or chance outcome)."""

    turn: int
    player_id: int
    action: Any
    label: str
    is_chance: bool = False
    elapsed_sec: float = 0.0


@dataclass
class GameSession:
    """One live game accessed over a WebSocket.

    The session is created by :class:`GameManager` from a seat layout
    (e.g. ``["human", "mcts"]``) and then driven step-by-step.
    """

    session_id: str
    game_key: str
    game: Game
    adapter: GameViewAdapter
    agents: list[Agent | None]
    agent_keys: list[str]
    seed: int
    state: Any = None
    history: list[MoveRecord] = field(default_factory=list)
    undo_stack: list[Any] = field(default_factory=list)
    chance_rng: random.Random = field(default_factory=random.Random)
    created_at: float = field(default_factory=time.time)
    viewer_pid: int = 0
    owner_token: str = field(default_factory=lambda: uuid.uuid4().hex)
    revision: int = 0
    expiry: asyncio.TimerHandle | None = None
    closed: bool = False
    advancement_task: Any = None
    listeners: set[Any] = field(default_factory=set)
    _advance_lock: Any = field(default_factory=asyncio.Lock)
    _worker: Any = None
    _reset_pending: bool = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Initialise the game state."""
        self.state = self.game.initial_state()
        self.history.clear()
        self.undo_stack.clear()

    def is_terminal(self) -> bool:
        return self.game.is_terminal(self.state)

    def current_player(self) -> int:
        return self.game.current_player(self.state)

    def is_chance(self) -> bool:
        return self.game.is_chance_node(self.state)

    def current_agent(self) -> Agent | None:
        if self.is_terminal() or self.is_chance():
            return None
        return self.agents[self.current_player()]

    def is_human_turn(self) -> bool:
        return (
            not self.is_terminal()
            and not self.is_chance()
            and self.agents[self.current_player()] is None
        )

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def effective_viewer_pid(self, viewer_pid: int | None = None) -> int:
        """Return the player perspective to render for this state.

        Shared-screen human games should show the active human player's
        private information. Otherwise, keep the session's configured viewer.
        """
        if viewer_pid is not None:
            return max(-1, min(viewer_pid, self.game.num_players - 1))
        if self.is_human_turn():
            return self.current_player()
        return max(0, min(self.viewer_pid, self.game.num_players - 1))

    def render_payload(self, viewer_pid: int | None = None) -> dict[str, Any]:
        """Produce the JSON payload describing the current visual state."""
        vp = self.effective_viewer_pid(viewer_pid)
        data = self.adapter.render_data(self.game, self.state, vp)
        return data

    def legal_actions_payload(self, viewer_pid: int | None = None) -> list[dict[str, Any]]:
        """List of legal actions in JSON form (empty at chance / terminal)."""
        if (
            self.is_terminal()
            or self.is_chance()
            or self.effective_viewer_pid(viewer_pid) != self.current_player()
        ):
            return []
        return self.adapter.legal_actions_payload(self.game, self.state)

    def action_schema(self, viewer_pid: int | None = None) -> dict[str, Any]:
        """Per-phase schema for building the frontend action picker."""
        if (
            self.is_terminal()
            or self.is_chance()
            or self.effective_viewer_pid(viewer_pid) != self.current_player()
        ):
            return {"type": "none"}
        return self.adapter.action_schema(self.game, self.state)

    def rewards(self) -> dict[int, float] | None:
        if not self.is_terminal():
            return None
        return self.game.rewards(self.state)

    def winner(self) -> int | None:
        return winner_from_rewards(self.rewards())

    def full_state_message(self, viewer_pid: int | None = None) -> dict[str, Any]:
        """All fields needed by the frontend for a single ``state_update``."""
        vp = self.effective_viewer_pid(viewer_pid)
        rewards = self.rewards()
        return {
            "session_id": self.session_id,
            "game": self.game_key,
            "render_data": self.render_payload(vp),
            "action_schema": self.action_schema(vp),
            "legal_actions": self.legal_actions_payload(vp),
            "current_player": (None if self.is_terminal() else self.current_player()),
            "viewer_pid": vp,
            "is_terminal": self.is_terminal(),
            "is_chance": self.is_chance(),
            "is_human_turn": self.is_human_turn() and vp == self.current_player(),
            "turn": len(self.history),
            "revision": self.revision,
            "agents": self.agent_keys,
            "rewards": rewards,
            "winner": winner_from_rewards(rewards),
            "num_players": self.game.num_players,
            "seed_derivation": BROWSER_SEED_VERSION,
        }

    # ------------------------------------------------------------------
    # Advance the game loop
    # ------------------------------------------------------------------

    def _sample_chance(self) -> Any:
        """Sample a chance action from the state's distribution."""
        try:
            return self.game.sample_chance_action(self.state, self.chance_rng)
        except ValueError:
            return None

    def _record_and_apply(
        self,
        action: Any,
        player_id: int,
        is_chance: bool,
        elapsed_sec: float = 0.0,
    ) -> MoveRecord:
        """Apply an action and store the undo token + history record."""
        self.revision += 1
        token = self.game.apply_action(self.state, action)
        record = MoveRecord(
            turn=len(self.history),
            player_id=player_id,
            action=action,
            label=self.adapter.describe_action(self.game, action),
            is_chance=is_chance,
            elapsed_sec=elapsed_sec,
        )
        self.history.append(record)
        self.undo_stack.append(token)
        return record

    async def advance_until_human(self, **kwargs: Any) -> None:
        # One owner includes the executor worker, even if its awaiter is cancelled.
        async with self._advance_lock:
            if self._worker is not None:
                await asyncio.shield(self._worker)
                self._worker = None
            if self._reset_pending:
                for agent in self.agents:
                    if agent is not None:
                        agent.reset()
                self._reset_pending = False
            if not self.closed:
                await self._advance_until_human(**kwargs)

    def _owns_turn(self, revision: int, pid: int, agent: Agent) -> bool:
        return (
            not self.closed
            and self.revision == revision
            and not self.is_terminal()
            and not self.is_chance()
            and self.current_player() == pid
            and self.current_agent() is agent
        )

    async def _advance_until_human(
        self,
        on_move: Callable[[MoveRecord], Awaitable[None]] | None = None,
        on_thinking: Callable[[int, str], Awaitable[None]] | None = None,
        executor: Any | None = None,
        max_steps: int = 10_000,
    ) -> None:
        """Run chance + AI moves until a human input is required or terminal.

        ``on_move`` and ``on_thinking`` are optional async callbacks so the
        WebSocket code can stream progress updates to the client.
        """
        loop = asyncio.get_running_loop()
        for _ in range(max_steps):
            if self.closed or self.is_terminal():
                return
            if self.is_chance():
                action = self._sample_chance()
                if action is None:
                    raise RuntimeError("Chance node has no valid outcome")
                record = self._record_and_apply(action, -1, True)
                if on_move:
                    await on_move(record)
                continue

            agent = self.current_agent()
            if agent is None:
                return  # human turn — stop here

            pid = self.current_player()
            revision = self.revision
            snapshot = self.game.clone_state(self.state)

            if on_thinking:
                await on_thinking(pid, self.agent_keys[pid])
            if not self._owns_turn(revision, pid, agent):
                return

            t0 = time.perf_counter()
            self._worker = loop.run_in_executor(
                executor,
                agent.select_action,
                self.game,
                snapshot,
            )
            try:
                action = await asyncio.shield(self._worker)
            except asyncio.CancelledError:
                # Cancellation cannot stop a running Python thread. Observe it
                # before allowing another search or resetting the mutable agent.
                try:
                    await asyncio.shield(self._worker)
                finally:
                    self._reset_pending = True
                raise
            except Exception:
                self._reset_pending = True
                if not self._owns_turn(revision, pid, agent):
                    return
                raise
            finally:
                if self._worker.done():
                    self._worker = None
            if not self._owns_turn(revision, pid, agent):
                return
            elapsed = time.perf_counter() - t0

            legal = self.game.legal_actions(self.state)
            if action not in legal:
                raise RuntimeError(
                    f"Agent {self.agent_keys[pid]} (player {pid}) produced an "
                    f"illegal action: {action!r}"
                )

            record = self._record_and_apply(action, pid, False, elapsed)
            if on_move:
                await on_move(record)

        if not self.closed and not self.is_terminal() and not self.is_human_turn():
            raise RuntimeError(f"Session exceeded its {max_steps} step limit")

    def apply_human_action(self, raw_action: dict[str, Any]) -> MoveRecord:
        """Decode + apply a human action submitted from the UI."""
        if self.is_terminal():
            raise RuntimeError("Game is over — cannot apply action.")
        if self.is_chance():
            raise RuntimeError("State is at a chance node — advance the game loop first.")
        pid = self.current_player()
        if self.agents[pid] is not None:
            raise RuntimeError(
                f"Seat {pid} is controlled by agent {self.agent_keys[pid]}, not a human."
            )
        action = self.adapter.encode_action(self.state, raw_action)
        legal = self.game.legal_actions(self.state)
        if action not in legal:
            raise ValueError(f"Illegal action {raw_action!r} (decoded {action!r}).")
        return self._record_and_apply(action, pid, False)

    def undo_last(self) -> MoveRecord | None:
        """Return to the last human decision, or the last AI decision in AI-only games."""
        has_human = any(agent is None for agent in self.agents)
        for target in reversed(self.history):
            if not target.is_chance and (not has_human or self.agents[target.player_id] is None):
                break
        else:
            # Opening deals and AI moves alone give a human nothing to take back.
            return None

        self.revision += 1
        self._reset_pending = True
        while len(self.history) > target.turn:
            self.game.undo_action(self.state, self.undo_stack.pop())
            self.history.pop()
        return target

    # ------------------------------------------------------------------
    # Replay helpers
    # ------------------------------------------------------------------

    def record_label(self, record: MoveRecord, viewer_pid: int | None = None) -> str:
        # Private chance outcomes stay in the internal replay only. Their
        # recipient can see the resulting hand in their authorized snapshot.
        if record.is_chance and self.game_key in {"odin", "schotten_totten", "solitaire"}:
            return "Private draw" if self.game_key != "odin" else "Card dealt"
        return record.label

    def history_payload(self, viewer_pid: int | None = None) -> list[dict[str, Any]]:
        """JSON view of the move history (for the sidebar / replay bar)."""
        return [
            {
                "turn": r.turn,
                "player_id": r.player_id,
                "label": self.record_label(r, viewer_pid),
                "is_chance": r.is_chance,
                "elapsed_sec": round(r.elapsed_sec, 3),
            }
            for r in self.history
        ]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def build_session(
    game_key: str,
    seat_agents: list[str],
    seed: int | None = None,
    game_options: dict[str, Any] | None = None,
) -> GameSession:
    """Construct a new :class:`GameSession` from high-level inputs.

    Args:
        game_key: Key into :func:`interface.registry.get_game_registry`.
        seat_agents: One agent key per seat (e.g. ``["human", "mcts"]``).
        seed: Random seed for the game (also used for chance RNG).
        game_options: Additional kwargs forwarded to the game factory.

    Returns:
        A fully configured ``GameSession`` with ``state`` already set up.
    """
    spec: GameSpec = get_game_spec(game_key)
    num_players = len(seat_agents)

    if num_players < spec.min_players or num_players > spec.max_players:
        raise ValueError(
            f"{spec.display_name} supports {spec.min_players}-"
            f"{spec.max_players} players, got {num_players}."
        )

    session_seed = seed if seed is not None else random_seed()

    game = spec.make_game(num_players, session_seed, game_options)
    adapter = spec.adapter_factory()

    agents: list[Agent | None] = []
    agent_keys: list[str] = []
    for i, key in enumerate(seat_agents):
        agent_spec: AgentSpec = get_agent_spec(key)
        if agent_spec.supported_games is not None and game_key not in agent_spec.supported_games:
            supported = ", ".join(agent_spec.supported_games)
            raise ValueError(
                f"Agent {key!r} does not support game {game_key!r}; supported games: {supported}."
            )
        label = f"{agent_spec.display_name} (P{i})"
        if agent_spec.is_human:
            agents.append(None)
        else:
            assert agent_spec.factory is not None
            raw_agent = call_seeded_factory(
                partial(agent_spec.factory, game, label),
                derive_seed(session_seed, f"{BROWSER_SEED_VERSION}.agent.{i}"),
            )
            # POLICY: every non-human agent on an imperfect-information
            # game is wrapped with a determinization sampler so it
            # cannot read hidden information. See README § "Imperfect-
            # Information Policy" — DO NOT remove this unless you add an
            # equivalent safeguard.
            safe_agent = wrap_if_imperfect(
                raw_agent,
                game,
                num_worlds=PIMC_WORLDS_BY_GAME.get(game_key, DEFAULT_PIMC_WORLDS),
                seed=derive_seed(session_seed, f"{BROWSER_SEED_VERSION}.worlds.{i}"),
            )
            agents.append(safe_agent)
        agent_keys.append(key)

    viewer_pid = next(
        (i for i, a in enumerate(agents) if a is None),
        0,
    )

    session = GameSession(
        session_id=uuid.uuid4().hex,
        game_key=game_key,
        game=game,
        adapter=adapter,
        agents=agents,
        agent_keys=agent_keys,
        seed=session_seed,
        chance_rng=random.Random(session_seed),
        viewer_pid=viewer_pid,
    )
    session.start()
    return session
