"""Tree search agents: Minimax and Alpha-Beta powered agents."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agents.base import Agent, SearchStats
from algorithms.constants import (
    ALPHABETA_DEFAULT_DEPTH,
    ALPHABETA_DEPTH_BY_GAME,
)
from algorithms.minimax.search import (
    ChanceSampling,
    alphabeta_iterative_deepening,
    alphabeta_root_scores,
    minimax_root_scores,
)
from algorithms.search_metadata import search_metadata
from engine.action_policy import ActionPolicyMode
from engine.game import Game


def default_alphabeta_depth(game_or_name: Game | str | None) -> int:
    """Return the recommended AlphaBeta depth for ``game_or_name``.

    Accepts a ``Game`` instance or a game-key string (``"schotten_totten"``).
    Falls back to ``ALPHABETA_DEFAULT_DEPTH`` for unknown string keys.

    Schotten Totten is intentionally capped at depth=2 because every PLAY
    action triggers a chance node with up to ~48 outcomes. At depth=3 the
    search expands two of these layers (~48² paths × PIMC worlds), making
    per-move latency > 1 s in tournaments. See docs/archive/PROFILER.md §5.
    """
    if game_or_name is None:
        return ALPHABETA_DEFAULT_DEPTH
    if isinstance(game_or_name, Game):
        return game_or_name.recommended_alphabeta_depth()
    return ALPHABETA_DEPTH_BY_GAME.get(game_or_name.lower(), ALPHABETA_DEFAULT_DEPTH)


class _StatsMixin:
    """Shared ``last_search_stats`` plumbing for the two tree-search agents.

    Both agents produce one action + one depth + one wall time per
    ``select_action``; the stats payload is identical shape. Keeping
    the plumbing in a mixin means MinimaxAgent / AlphaBetaAgent only
    differ where they actually differ (which algorithm they call).
    """

    _last_stats: SearchStats | None

    def _record(
        self,
        *,
        label: str,
        depth: int,
        action: Any,
        elapsed: float,
        algo: str,
        root_value: float | None = None,
        extra: dict | None = None,
    ) -> None:
        pv = [action] if action is not None else []
        extra = dict(extra or {})
        payload = search_metadata(
            algo=algo,
            selector_mode=extra.pop("selector_mode", algo),
            forced_action=extra.pop("forced_action", False),
            single_legal_action=extra.pop("single_legal_action", None),
            chance_outcome_mode=extra.pop("chance_outcome_mode", None),
            leaf_value_source=extra.pop("leaf_value_source", None),
            node_count=extra.pop("node_count", None),
            depth=depth,
            max_depth=extra.pop("max_depth", None),
            completed_depth=extra.pop("completed_depth", None),
            timed_out=extra.pop("timed_out", None),
            **extra,
        )
        self._last_stats = SearchStats(
            label=label,
            iterations=0,  # tree search doesn't have a rollout count
            elapsed_sec=elapsed,
            principal_variation=pv,
            root_value=root_value,
            extra=payload,
        )

    def last_search_stats(self) -> SearchStats | None:
        return getattr(self, "_last_stats", None)


class MinimaxAgent(_StatsMixin, Agent):
    """Agent that uses Minimax search to select actions."""

    def __init__(
        self,
        depth: int = 3,
        evaluator: Callable | None = None,
        sampling: ChanceSampling | None = None,
        label: str | None = None,
    ) -> None:
        super().__init__(label=label or f"Minimax(d={depth})")
        self.depth = depth
        self.evaluator = evaluator
        self.sampling = sampling
        self._last_stats: SearchStats | None = None

    def select_action(self, game: Game, state: Any) -> Any:
        result = minimax_root_scores(
            game,
            state,
            depth=self.depth,
            evaluator=self.evaluator,
            sampling=self.sampling,
        )
        action = result.chosen_action
        single_legal = int(result.metadata.get("root_filtered_count", 0)) == 1
        self._record(
            label=self.label,
            depth=self.depth,
            action=action,
            elapsed=result.elapsed_sec,
            algo="minimax",
            root_value=result.root_value,
            extra={
                "node_count": result.node_count,
                "search_result": result,
                "selector_mode": "minimax",
                "single_legal_action": single_legal,
                "chance_outcome_mode": _chance_outcome_mode(self.sampling),
                "leaf_value_source": _leaf_value_source(self.evaluator),
                **_action_policy_extra(result.metadata),
            },
        )
        return action


class AlphaBetaAgent(_StatsMixin, Agent):
    """Agent that uses Alpha-Beta pruning search to select actions.

    ``sampling`` controls chance-node abstraction + progressive sparse
    sampling. ``None`` uses the exact chance distribution. Pass an explicit
    :class:`ChanceSampling` to also enable sparse sampling (e.g.
    ``ChanceSampling(max_samples=8, full_above_depth=2)`` for
    approximate deep-node evaluation).
    """

    def __init__(
        self,
        depth: int = 3,
        evaluator: Callable | None = None,
        move_ordering: Callable | None = None,
        sampling: ChanceSampling | None = None,
        time_limit_sec: float | None = None,
        iterative_deepening: bool = False,
        use_transposition_table: bool = False,
        action_policy_mode: str = ActionPolicyMode.RULES,
        label: str | None = None,
        exact_root_scores: bool = False,
    ) -> None:
        super().__init__(label=label or f"AlphaBeta(d={depth})")
        self.exact_root_scores = exact_root_scores
        self.depth = depth
        self.evaluator = evaluator
        self.move_ordering = move_ordering
        self.sampling = sampling
        self.time_limit_sec = time_limit_sec
        self.iterative_deepening = iterative_deepening
        self.use_transposition_table = use_transposition_table
        self.action_policy_mode = action_policy_mode
        self._last_stats: SearchStats | None = None

    def select_action(self, game: Game, state: Any) -> Any:
        if self.iterative_deepening or self.time_limit_sec is not None:
            result = alphabeta_iterative_deepening(
                game,
                state,
                max_depth=self.depth,
                evaluator=self.evaluator,
                move_ordering=self.move_ordering,
                sampling=self.sampling,
                time_limit_sec=self.time_limit_sec,
                use_transposition_table=self.use_transposition_table,
                action_policy_mode=self.action_policy_mode,
                exact_root_scores=self.exact_root_scores,
            )
        else:
            result = alphabeta_root_scores(
                game,
                state,
                depth=self.depth,
                evaluator=self.evaluator,
                move_ordering=self.move_ordering,
                sampling=self.sampling,
                use_transposition_table=self.use_transposition_table,
                action_policy_mode=self.action_policy_mode,
                exact_root_scores=self.exact_root_scores,
            )
        action = result.chosen_action
        completed_depth = int(result.metadata.get("completed_depth", self.depth))
        single_legal = int(result.metadata.get("root_filtered_count", 0)) == 1
        self._record(
            label=self.label,
            depth=completed_depth,
            action=action,
            elapsed=result.elapsed_sec,
            algo=str(result.metadata.get("algo", "alphabeta")),
            root_value=result.root_value,
            extra={
                "chosen_action": action,
                "selector_mode": str(result.metadata.get("algo", "alphabeta")),
                "single_legal_action": single_legal,
                "completed_depth": completed_depth,
                "node_count": result.node_count,
                "search_result": result,
                "max_depth": self.depth,
                "timed_out": result.metadata.get("timed_out", False),
                "tt_hits": result.metadata.get("tt_hits", 0),
                "tt_stores": result.metadata.get("tt_stores", 0),
                "chance_outcome_mode": _chance_outcome_mode(self.sampling),
                "leaf_value_source": _leaf_value_source(self.evaluator),
                **_action_policy_extra(result.metadata),
            },
        )
        return action


def _chance_outcome_mode(sampling: ChanceSampling | None) -> str:
    if sampling is None:
        return "exact"
    if sampling.max_samples is not None and sampling.max_samples > 0:
        return f"{sampling.outcome_mode}_sparse_sampled"
    return sampling.outcome_mode


def _leaf_value_source(evaluator: Callable | None) -> str:
    if evaluator is None:
        return "game.heuristic_fast"
    return "custom_evaluator"


def _action_policy_extra(metadata: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "action_policy_mode",
        "root_legal_count",
        "root_filtered_count",
        "root_filter_applied",
        "root_filter_fallback",
    )
    return {key: metadata[key] for key in keys if key in metadata}
