"""Typed exception hierarchy for the game engine.

All framework-raised exceptions inherit from :class:`GameEngineError` so
callers can catch *any* framework error with one ``except`` clause
(``except GameEngineError``) while still being able to narrow to a
specific failure mode when they need to.

Design notes
------------

* Two of the subclasses multiply-inherit from a stdlib error
  (``UnknownGameError(GameEngineError, KeyError)``,
  ``UnknownAgentError(GameEngineError, KeyError)``). This is
  deliberate: code that previously wrote ``except KeyError:`` when
  looking up an unknown game continues to work, while new code can
  narrow to ``except UnknownGameError:``.
* ``IllegalActionError`` is raised by ``Environment.run`` in strict
  mode (``strict=True``, the default). In lenient mode (``strict=False``)
  the environment logs a warning and terminates the match without
  raising — this is the behaviour the interactive shell relies on so
  that a human typo doesn't crash the session.
* ``MaxTurnsExceeded`` is a safety net: it should only ever trigger
  when ``game.is_terminal`` is broken or a game deadlocks. Prior to
  session-5 this failure was silent.

These classes intentionally carry structured data (player id, action,
legal action list) rather than only a formatted message — tests and
the shell both consume the structured fields. For worker processes,
__reduce__ supplies the actual constructor inputs and preserves additional
state such as the partial match attached by Environment.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class GameEngineError(Exception):
    """Base class for every exception raised by the framework.

    Catching this class (``except GameEngineError``) gives callers a
    single entry point to distinguish framework bugs / contract
    violations from unrelated Python exceptions (``ValueError`` thrown
    by user code, ``KeyboardInterrupt``, …).
    """


class IllegalActionError(GameEngineError):
    """An agent returned an action that is not in ``legal_actions(state)``.

    Raised by :meth:`engine.environment.Environment.run` when
    ``strict=True`` (the default for tournaments / benchmarks / RL).
    The shell runs with ``strict=False`` so a human typo terminates
    the match with a warning instead of an exception.

    Attributes:
        player_id: Seat that produced the illegal action.
        action: The offending action (opaque — could be any hashable).
        legal: Snapshot of the legal action list at the time of the call,
            provided for debugging (may be large; ``repr`` truncates).
    """

    def __init__(
        self,
        player_id: int,
        action: Any,
        legal: Sequence[Any],
        game_name: str = "",
    ) -> None:
        self.player_id = player_id
        self.action = action
        self.legal = list(legal)
        self.game_name = game_name
        legal_preview = ", ".join(repr(a) for a in self.legal[:5])
        if len(self.legal) > 5:
            legal_preview += f", … ({len(self.legal) - 5} more)"
        msg = (
            f"Player {player_id} returned illegal action {action!r}"
            f"{f' in {game_name}' if game_name else ''}. "
            f"Legal actions: [{legal_preview}]"
        )
        super().__init__(msg)

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.player_id, self.action, self.legal, self.game_name), vars(self)


class MaxTurnsExceeded(GameEngineError):
    """A match exceeded ``Environment.max_turns`` without reaching terminal.

    In practice this indicates either (a) a bug in the game's
    ``is_terminal``, (b) a deadlock between agents, or (c) the cap was
    set too low for the game in question. Pre-session-5 this failure
    returned zero rewards silently.
    """

    def __init__(self, game_name: str, max_turns: int) -> None:
        self.partial_result: Any = None
        self.game_name = game_name
        self.max_turns = max_turns
        super().__init__(
            f"Match in {game_name!r} exceeded max_turns={max_turns} "
            f"without reaching a terminal state. This is almost certainly "
            f"a bug in Game.is_terminal or a deadlock between agents."
        )

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.game_name, self.max_turns), vars(self)


class UnknownGameError(GameEngineError, KeyError):
    """The requested game key is not in :mod:`games.registry`.

    Multiply-inherits from ``KeyError`` so that legacy ``except KeyError``
    blocks around ``games.registry.get_game_spec`` continue to catch it.
    """

    def __init__(self, key: str, available: Sequence[str] = ()) -> None:
        self.key = key
        self.available = tuple(available)
        avail = ", ".join(sorted(self.available)) or "<none>"
        # Call GameEngineError.__init__ rather than KeyError's to avoid
        # KeyError's built-in ``repr``-wrapping of the message.
        GameEngineError.__init__(self, f"Unknown game key {key!r}. Known: [{avail}]")

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.key, self.available), vars(self)


class UnknownAgentError(GameEngineError, KeyError):
    """The requested agent kind is not in :mod:`agents.defaults`.

    Multiply-inherits from ``KeyError`` for the same reason as
    :class:`UnknownGameError`.
    """

    def __init__(self, kind: str, available: Sequence[str] = ()) -> None:
        self.kind = kind
        self.available = tuple(available)
        avail = ", ".join(sorted(self.available)) or "<none>"
        GameEngineError.__init__(self, f"Unknown agent kind {kind!r}. Known: [{avail}]")

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.kind, self.available), vars(self)


class AgentTimeoutError(GameEngineError):
    """An agent's ``select_action`` exceeded its wall-clock budget.

    Not raised by the current codebase (no time-limited match runner
    yet), but reserved here so that the first caller to enforce a per-move
    deadline doesn't have to invent an error class.
    """

    def __init__(self, player_id: int, budget_sec: float) -> None:
        self.player_id = player_id
        self.budget_sec = budget_sec
        super().__init__(
            f"Player {player_id} exceeded the select_action budget of {budget_sec:.3f}s."
        )

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.player_id, self.budget_sec), vars(self)


class ReproducibilityError(GameEngineError):
    """Raised when :class:`Environment` is asked to run in strict mode but
    the caller did not thread a seed into a stochastic game."""


__all__ = [
    "GameEngineError",
    "IllegalActionError",
    "MaxTurnsExceeded",
    "UnknownGameError",
    "UnknownAgentError",
    "AgentTimeoutError",
    "ReproducibilityError",
]
