"""
Abstract agent interface for the game engine.

All agents - human, random, heuristic, search-based, RL, and LLM -
must implement this single-method interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generic

from agents.profiles import INTERACTIVE, AgentProfile
from engine.game import Action, Game, State


@dataclass(frozen=True)
class SearchStats:
    """Diagnostic stats from an agent's most recent ``select_action`` call.

    Exposed via :meth:`Agent.last_search_stats`. Used by the web shell's
    "thinking" indicator and by analysis CLIs that want to compare
    search budgets across agents / games without having to crack open
    each agent's internals.

    All fields are optional / have sensible defaults so non-search
    agents can construct a ``SearchStats(label=self.label)`` without
    inventing numbers. Search agents populate ``iterations``,
    ``elapsed_sec``, and the ``principal_variation`` head action (at
    minimum — MCTS also reports ``extra["tree_reuse"]``; AlphaBeta
    populates ``extra["depth"]``).

    Attributes:
        label: Human-readable tag (usually ``Agent.label``).
        iterations: Rollouts (MCTS) / node expansions (AlphaBeta) /
            ``0`` for heuristic / random agents.
        elapsed_sec: Wall-clock time spent inside ``select_action``.
        principal_variation: Best-line of play as inferred from the
            search state. For MCTS this is typically just ``[chosen_action]``;
            for AlphaBeta with a transposition table this can be a
            full PV. For heuristic agents: the chosen action only.
        root_value: Estimated value of the returned action from the
            root's perspective, in the game's heuristic / reward range.
            ``None`` when not meaningful.
        extra: Free-form key/value store for agent-specific diagnostics
            (e.g. ``{"depth": 3}`` for AlphaBeta, ``{"tree_reuse": True}``
            for MCTS).
    """

    label: str
    iterations: int = 0
    elapsed_sec: float = 0.0
    principal_variation: list[Any] | None = None
    root_value: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class Agent(ABC, Generic[State, Action]):
    """Base class for all game-playing agents.

    Subclasses must implement ``select_action`` which receives the full
    game rules object and the current state, and returns the chosen action.

    Type parameters (docs/archive/REFACTOR.md §5 T4):
        State:  the game state type the agent operates on
        Action: the action type the agent returns

    Most existing agents (``RandomAgent``, ``HeuristicAgent``,
    ``MCTSAgent``, …) are game-generic and parameterise as
    ``Agent[Any, Any]``. Game-specific subclasses (e.g. a bespoke
    heuristic for Kingdomino) narrow to ``Agent[KingdominoState,
    KingdominoAction]`` to get type-checked state access in their
    internals.
    """

    # A raw seat keeps its profile across partial factories, pickling and reset.
    # The match resolves the outer sampling count against the actual game.
    play_profile: AgentProfile = INTERACTIVE

    def __init__(self, label: str | None = None) -> None:
        self._label = label

    @property
    def label(self) -> str:
        return self._label or type(self).__name__

    @property
    def handles_imperfect_information(self) -> bool:
        """True when the agent already samples legal information sets.

        Most agents need :class:`agents.determinization.DeterminizationWrapper`
        on imperfect-information games. Agents such as belief search can
        opt out because their own ``select_action`` implementation never
        searches the true hidden state directly.
        """
        return False

    @abstractmethod
    def select_action(self, game: Game[State, Action], state: State) -> Action:
        """Choose an action given the game rules and current state.

        The returned action must be one of ``game.legal_actions(state)``.
        """
        ...

    def notify_result(self, game: Game[State, Action], state: State, reward: float) -> None:
        """Called at game end with the final state and this agent's reward.

        Override for learning agents that need post-game updates.
        """
        pass

    def reset(self) -> None:
        """Reset any internal state between games."""
        pass

    def last_search_stats(self) -> SearchStats | None:
        """Return diagnostic stats from the most recent ``select_action``.

        Default: ``None``. Search-based agents override (see
        :class:`agents.mcts_agent.MCTSAgent`,
        :class:`agents.tree_search_agent.AlphaBetaAgent`).
        """
        return None

    def __repr__(self) -> str:
        return f"{type(self).__name__}(label={self.label!r})"
