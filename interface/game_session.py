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
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional

from agents.base import Agent
from agents.determinization import wrap_if_imperfect
from engine.game import Game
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
PIMC_WORLDS_BY_GAME = {
    # Solitaire has one player and a large hidden stock/tableau space. A small
    # PIMC ensemble still prevents exact hidden-state cheating while keeping
    # interactive MCTS and AlphaBeta latency usable in the browser.
    "solitaire": 4,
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
    agents: List[Optional[Agent]]
    agent_keys: List[str]
    seed: int
    state: Any = None
    history: List[MoveRecord] = field(default_factory=list)
    undo_stack: List[Any] = field(default_factory=list)
    chance_rng: random.Random = field(default_factory=random.Random)
    created_at: float = field(default_factory=time.time)
    viewer_pid: int = 0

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

    def current_agent(self) -> Optional[Agent]:
        if self.is_terminal() or self.is_chance():
            return None
        return self.agents[self.current_player()]

    def is_human_turn(self) -> bool:
        agent = self.current_agent()
        return not self.is_terminal() and not self.is_chance() and agent is None

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def effective_viewer_pid(self, viewer_pid: Optional[int] = None) -> int:
        """Return the player perspective to render for this state.

        Shared-screen human games should show the active human player's
        private information. Otherwise, keep the session's configured viewer.
        """
        if viewer_pid is not None:
            return max(0, min(viewer_pid, self.game.num_players - 1))
        if self.is_human_turn():
            return self.current_player()
        return max(0, min(self.viewer_pid, self.game.num_players - 1))

    def render_payload(self, viewer_pid: Optional[int] = None) -> Dict[str, Any]:
        """Produce the JSON payload describing the current visual state."""
        vp = self.effective_viewer_pid(viewer_pid)
        data = self.adapter.render_data(self.game, self.state, vp)
        return data

    def legal_actions_payload(self) -> List[Dict[str, Any]]:
        """List of legal actions in JSON form (empty at chance / terminal)."""
        if self.is_terminal() or self.is_chance():
            return []
        return self.adapter.legal_actions_payload(self.game, self.state)

    def action_schema(self) -> Dict[str, Any]:
        """Per-phase schema for building the frontend action picker."""
        if self.is_terminal() or self.is_chance():
            return {"type": "none"}
        return self.adapter.action_schema(self.game, self.state)

    def rewards(self) -> Optional[Dict[int, float]]:
        if not self.is_terminal():
            return None
        return self.game.rewards(self.state)

    def winner(self) -> Optional[int]:
        rewards = self.rewards()
        if not rewards:
            return None
        best = max(rewards.values())
        if len(rewards) == 1 and best <= 0.0:
            return None
        winners = [p for p, r in rewards.items() if r == best]
        return winners[0] if len(winners) == 1 else None

    def full_state_message(self, viewer_pid: Optional[int] = None) -> Dict[str, Any]:
        """All fields needed by the frontend for a single ``state_update``."""
        vp = self.effective_viewer_pid(viewer_pid)
        return {
            "session_id": self.session_id,
            "game": self.game_key,
            "render_data": self.render_payload(vp),
            "action_schema": self.action_schema(),
            "legal_actions": self.legal_actions_payload(),
            "current_player": (None if self.is_terminal() else self.current_player()),
            "viewer_pid": vp,
            "is_terminal": self.is_terminal(),
            "is_chance": self.is_chance(),
            "is_human_turn": self.is_human_turn(),
            "turn": len(self.history),
            "agents": self.agent_keys,
            "rewards": self.rewards(),
            "winner": self.winner(),
            "num_players": self.game.num_players,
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

    async def advance_until_human(
        self,
        on_move: Optional[Callable[[MoveRecord], Awaitable[None]]] = None,
        on_thinking: Optional[Callable[[int, str], Awaitable[None]]] = None,
        executor: Optional[Any] = None,
        max_steps: int = 10_000,
    ) -> None:
        """Run chance + AI moves until a human input is required or terminal.

        ``on_move`` and ``on_thinking`` are optional async callbacks so the
        WebSocket code can stream progress updates to the client.
        """
        loop = asyncio.get_running_loop()
        steps = 0
        while steps < max_steps:
            steps += 1
            if self.is_terminal():
                return
            if self.is_chance():
                action = self._sample_chance()
                if action is None:
                    return
                record = self._record_and_apply(action, -1, True)
                if on_move:
                    await on_move(record)
                continue

            agent = self.current_agent()
            if agent is None:
                return  # human turn — stop here

            pid = self.current_player()
            if on_thinking:
                await on_thinking(pid, self.agent_keys[pid])

            t0 = time.perf_counter()
            action = await loop.run_in_executor(
                executor,
                agent.select_action,
                self.game,
                self.state,
            )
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

    def apply_human_action(self, raw_action: Dict[str, Any]) -> MoveRecord:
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

    def undo_last(self) -> Optional[MoveRecord]:
        """Undo the last non-chance action (and any preceding chance actions).

        Returns the undone record or ``None`` if the stack is empty.

        Useful for "take back" during human play — it rolls back chance
        draws automatically so the human re-plays against a fresh chance
        sample next time ``advance_until_human`` runs.
        """
        if not self.undo_stack:
            return None
        undone: Optional[MoveRecord] = None
        while self.undo_stack:
            token = self.undo_stack.pop()
            record = self.history.pop()
            self.game.undo_action(self.state, token)
            undone = record
            if not record.is_chance:
                break
        return undone

    # ------------------------------------------------------------------
    # Replay helpers
    # ------------------------------------------------------------------

    def history_payload(self) -> List[Dict[str, Any]]:
        """JSON view of the move history (for the sidebar / replay bar)."""
        return [
            {
                "turn": r.turn,
                "player_id": r.player_id,
                "label": r.label,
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
    seat_agents: List[str],
    seed: Optional[int] = None,
    game_options: Optional[Dict[str, Any]] = None,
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

    agents: List[Optional[Agent]] = []
    agent_keys: List[str] = []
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
            raw_agent = agent_spec.factory(game, label)
            # POLICY: every non-human agent on an imperfect-information
            # game is wrapped with a determinization sampler so it
            # cannot read hidden information. See README § "Imperfect-
            # Information Policy" — DO NOT remove this unless you add an
            # equivalent safeguard.
            safe_agent = wrap_if_imperfect(
                raw_agent,
                game,
                num_worlds=PIMC_WORLDS_BY_GAME.get(game_key, DEFAULT_PIMC_WORLDS),
                seed=session_seed + i,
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
