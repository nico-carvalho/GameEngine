"""
Game environment: runs a complete game with a set of agents.

The Environment orchestrates the game loop, calling agents for actions,
applying them to the state, and collecting results. It supports both
silent execution (for tournaments) and verbose mode (for human play).

Chance nodes (GDL 'random' player) are handled automatically: the
Environment samples from chance_outcomes() using a seeded RNG so that
agents never need to act at chance nodes.

Error policy (post-session-6)
-----------------------------

By default (``strict=True``):

* Illegal agent actions raise :class:`engine.errors.IllegalActionError`.
* Exceeding ``max_turns`` raises :class:`engine.errors.MaxTurnsExceeded`.
* If ``strict_reproducible=True`` and the game declares
  ``GameType.STOCHASTIC``, constructing the environment without a
  ``chance_seed`` raises :class:`engine.errors.ReproducibilityError`.

Lenient mode (``strict=False``) preserves the pre-session-6 shell
behaviour: illegal actions / turn exhaustion terminate the match with a
``logging.warning`` and zero rewards, so a human typo in the web UI
doesn't crash the session.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from engine.errors import (
    IllegalActionError,
    MaxTurnsExceeded,
    ReproducibilityError,
)
from engine.game import Game, GameType
from engine.logging import get_logger

if TYPE_CHECKING:
    from agents.base import Agent, SearchStats

log = get_logger(__name__)


class MatchObserver(Protocol):
    """Read-only lifecycle hook for analytics and diagnostics.

    Environment always passes cloned states so observers cannot alter the
    authoritative match. Implementations should treat callbacks as append-only.
    """

    def on_match_start(self, game: Game, state: Any, agent_labels: dict[int, str]) -> None: ...

    def on_decision(
        self,
        game: Game,
        state: Any,
        turn: int,
        player_id: int,
        action: Any,
        legal_actions: list[Any],
        elapsed_sec: float,
        search_stats: SearchStats | None,
    ) -> None: ...

    def on_chance(self, game: Game, state: Any, turn: int, action: Any) -> None: ...

    def on_match_end(self, game: Game, state: Any, result: MatchResult) -> None: ...


@dataclass
class MoveRecord:
    """A single move in a match."""

    turn: int
    player_id: int
    action: Any
    elapsed_sec: float


def winner_from_rewards(rewards: Mapping[int, float] | None) -> int | None:
    """Return a unique winner, excluding ties and non-winning solo results."""
    if not rewards:
        return None
    best = max(rewards.values())
    if len(rewards) == 1 and best <= 0.0:
        return None
    winners = [pid for pid, reward in rewards.items() if reward == best]
    return winners[0] if len(winners) == 1 else None


@dataclass
class MatchResult:
    """Result of a completed game."""

    game_name: str
    rewards: dict[int, float]
    num_turns: int
    moves: list[MoveRecord] = field(default_factory=list)
    total_time_sec: float = 0.0
    agent_labels: dict[int, str] = field(default_factory=dict)
    #: ``True`` if the loop reached ``game.is_terminal(state)`` normally;
    #: ``False`` if it exited via an illegal action / turn cap (only
    #: possible in lenient mode — strict mode raises instead).
    terminated_cleanly: bool = True
    #: If the match aborted (``terminated_cleanly=False``), why.
    abort_reason: str | None = None
    #: Compact game-provided terminal reason, when the final state is terminal.
    terminal_reason: str | None = None
    #: Compact game-provided metrics for the final state.
    state_metrics: dict[str, Any] = field(default_factory=dict)

    failed_seat: int | None = None
    #: Configured outer budgets in seat order, when run by the batch runner.
    #: Agents handling their own beliefs and perfect-information games bypass sampling.
    pimc_worlds: tuple[int, ...] = ()

    @property
    def capped(self) -> bool:
        return self.abort_reason in {
            "MaxTurnsExceeded",
            "max_turns_exceeded",
        } or self.terminal_reason in {"max_turns_exceeded", "max_game_length"}

    @property
    def score_eligible(self) -> bool:
        return self.terminated_cleanly and not self.capped

    @property
    def winner(self) -> int | None:
        return winner_from_rewards(self.rewards)


class Environment:
    """Runs a complete game with agents.

    Chance nodes are resolved automatically by calling
    ``game.sample_chance_action()`` using an internal RNG.

    Args:
        game: The game rules.
        agents: One agent per player.
        verbose: Print state each turn.
        render_fn: Custom render function.
        max_turns: Safety limit on total actions. When hit:
            - ``strict=True`` raises :class:`MaxTurnsExceeded`;
            - ``strict=False`` logs a warning and returns zero rewards.
        chance_seed: Seed for the RNG that resolves chance nodes.
            If None, a non-deterministic seed is used (unless
            ``strict_reproducible=True`` for a stochastic game).
        strict: When ``True`` (default for tournaments / RL /
            benchmarks), illegal actions and turn exhaustion raise
            typed exceptions. When ``False``, the shell's lenient
            behaviour is preserved.
        strict_reproducible: When ``True`` on a stochastic game,
            require an explicit ``chance_seed`` at construction. Off
            by default so ad-hoc play / UI sessions keep working.
    """

    def __init__(
        self,
        game: Game,
        agents: Sequence[Agent[Any, Any]],
        verbose: bool = False,
        render_fn: Callable | None = None,
        max_turns: int = 10_000,
        chance_seed: int | None = None,
        strict: bool = True,
        strict_reproducible: bool = False,
        initial_state: Any | None = None,
        log_aborts: bool = True,
        observer: MatchObserver | None = None,
    ) -> None:
        if len(agents) != game.num_players:
            raise ValueError(f"Expected {game.num_players} agents, got {len(agents)}")
        if (
            strict_reproducible
            and (GameType.STOCHASTIC in game.game_type)
            and game.requires_chance_seed_for_reproducibility
            and chance_seed is None
        ):
            raise ReproducibilityError(
                f"Game {game.name!r} is STOCHASTIC and strict_reproducible=True "
                f"but chance_seed is None. Pass an explicit seed (e.g. "
                f"chance_seed=match_index) to make this match reproducible."
            )
        self.game = game
        self.agents = list(agents)
        self.verbose = verbose
        self.render_fn = render_fn
        self.max_turns = max_turns
        self.strict = strict
        self._chance_rng = random.Random(chance_seed)
        self.initial_state = initial_state
        self.log_aborts = log_aborts
        self.observer = observer

    def run(self) -> MatchResult:
        """Execute a full game and return the result."""
        for agent in self.agents:
            agent.reset()

        state = (
            self.game.clone_state(self.initial_state)
            if self.initial_state is not None
            else self.game.initial_state()
        )
        moves: list[MoveRecord] = []
        turn = 0
        t0 = time.perf_counter()
        aborted: str | None = None

        agent_labels = {i: getattr(a, "label", type(a).__name__) for i, a in enumerate(self.agents)}
        if self.observer is not None:
            self.observer.on_match_start(
                self.game, self.game.clone_state(state), dict(agent_labels)
            )

        def attach_failure(error: Exception, pid: int, action: Any, elapsed: float) -> None:
            """Keep completed work and the failed decision without changing strict errors."""
            result = MatchResult(
                game_name=self.game.name,
                rewards={
                    i: float(i != pid) if isinstance(error, IllegalActionError) else 0.0
                    for i in range(self.game.num_players)
                },
                num_turns=turn,
                moves=[*moves, MoveRecord(turn, pid, action, elapsed)],
                total_time_sec=time.perf_counter() - t0,
                agent_labels=agent_labels,
                terminated_cleanly=False,
                abort_reason=type(error).__name__,
                failed_seat=pid,
                state_metrics=self.game.state_metrics(state),
            )
            error.__dict__["partial_result"] = result
            if self.observer is not None:
                self.observer.on_match_end(self.game, self.game.clone_state(state), result)

        while not self.game.is_terminal(state) and turn < self.max_turns:
            if self.game.is_chance_node(state):
                action = self._sample_chance(state)
                if self.observer is not None:
                    self.observer.on_chance(self.game, self.game.clone_state(state), turn, action)
                self.game.apply_action(state, action)
                turn += 1
                continue

            player_id = self.game.current_player(state)
            agent = self.agents[player_id]

            if self.verbose:
                self._display(state)

            t_move = time.perf_counter()
            try:
                action = agent.select_action(self.game, state)
            except Exception as search_error:
                attach_failure(search_error, player_id, None, time.perf_counter() - t_move)
                raise
            elapsed = time.perf_counter() - t_move

            if action is None:
                legal = self.game.legal_actions(state)
                if self.strict:
                    error = IllegalActionError(
                        player_id=player_id,
                        action=None,
                        legal=legal,
                        game_name=self.game.name,
                    )
                    attach_failure(error, player_id, action, elapsed)
                    raise error
                aborted = f"agent_{player_id}_returned_none"
                if self.log_aborts:
                    log.warning(
                        "Player %d (%s) returned None; aborting match.",
                        player_id,
                        agent_labels.get(player_id, "?"),
                    )
                break

            legal = self.game.legal_actions(state)
            if action not in legal:
                msg = (
                    f"Player {player_id} ({agent_labels.get(player_id, '?')}) "
                    f"returned illegal action {action!r}"
                )
                if self.strict:
                    error = IllegalActionError(
                        player_id=player_id,
                        action=action,
                        legal=legal,
                        game_name=self.game.name,
                    )
                    attach_failure(error, player_id, action, elapsed)
                    raise error
                if self.log_aborts:
                    log.warning("%s; aborting match (strict=False).", msg)
                aborted = f"illegal_action_player_{player_id}"
                break

            if self.observer is not None:
                self.observer.on_decision(
                    self.game,
                    self.game.clone_state(state),
                    turn,
                    player_id,
                    action,
                    list(legal),
                    elapsed,
                    agent.last_search_stats(),
                )

            self.game.apply_action(state, action)
            moves.append(MoveRecord(turn, player_id, action, elapsed))
            turn += 1

        if self.verbose:
            self._display(state)

        hit_turn_cap = (
            not self.game.is_terminal(state) and turn >= self.max_turns and aborted is None
        )
        if hit_turn_cap:
            if self.log_aborts and not self.strict:
                log.warning(
                    "Match in %r hit max_turns=%d without reaching terminal "
                    "(strict=False); returning zero rewards.",
                    self.game.name,
                    self.max_turns,
                )
            aborted = "max_turns_exceeded"

        total_time = time.perf_counter() - t0
        terminal_reason = self.game.terminal_reason(state) if self.game.is_terminal(state) else None
        state_metrics = self.game.state_metrics(state)
        rewards = (
            self.game.rewards(state)
            if self.game.is_terminal(state)
            else {i: 0.0 for i in range(self.game.num_players)}
        )

        if aborted is None and self.game.is_terminal(state):
            for player_id, agent in enumerate(self.agents):
                agent.notify_result(
                    self.game,
                    self.game.clone_state(state),
                    rewards.get(player_id, 0.0),
                )

        result = MatchResult(
            game_name=self.game.name,
            rewards=rewards,
            num_turns=turn,
            moves=moves,
            total_time_sec=total_time,
            agent_labels=agent_labels,
            terminated_cleanly=(aborted is None),
            abort_reason=aborted,
            terminal_reason=terminal_reason,
            state_metrics=state_metrics,
        )
        if self.observer is not None:
            self.observer.on_match_end(self.game, self.game.clone_state(state), result)
        if hit_turn_cap and self.strict:
            cap_error = MaxTurnsExceeded(self.game.name, self.max_turns)
            cap_error.partial_result = result
            raise cap_error
        return result

    def _sample_chance(self, state: Any) -> Any:
        """Sample one action from the chance outcomes distribution."""
        return self.game.sample_chance_action(state, self._chance_rng)

    def _display(self, state: Any) -> None:
        if self.render_fn:
            self.render_fn(state)
        else:
            # Verbose rendering is user-facing output; keep it on stdout
            # rather than routing through logging.
            print(self.game.render_state(state))
            print()
