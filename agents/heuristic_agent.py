"""Heuristic agent: selects the action that maximizes a heuristic evaluation."""

from __future__ import annotations

from typing import Any, Callable

from agents.base import Agent, SearchStats
from algorithms.search_metadata import search_metadata
from engine.action_policy import ActionPolicyMode, select_actions
from engine.game import Game


class HeuristicAgent(Agent):
    """Greedy agent that picks the action maximizing a heuristic score.

    The evaluator can be:
    - None: uses game.heuristic(state, player_id)
    - A callable: evaluator(game, state, player_id) -> float
    """

    def __init__(
        self,
        evaluator: Callable[..., float] | None = None,
        label: str | None = None,
        *,
        action_policy_mode: str = ActionPolicyMode.GUARDED,
    ) -> None:
        super().__init__(label=label or "Heuristic")
        self._evaluator = evaluator
        self.action_policy_mode = action_policy_mode
        self._last_stats: SearchStats | None = None

    def select_action(self, game: Game, state: Any) -> Any:
        selection = select_actions(game, state, mode=self.action_policy_mode)
        actions = selection.actions
        if not actions:
            self._record(
                action=None,
                elapsed=0.0,
                selector_mode="no_legal_action",
                forced_action=False,
                single_legal_action=False,
            )
            return None

        import time

        t0 = time.perf_counter()
        player_id = game.current_player(state)
        forced = selection.forced_action
        if forced is not None:
            self._record(
                action=forced,
                elapsed=time.perf_counter() - t0,
                selector_mode="forced_action",
                forced_action=True,
                single_legal_action=len(actions) == 1,
                evaluated_actions=0,
                **selection.metadata,
            )
            return forced

        best_action = actions[0]
        best_score = float("-inf")

        for action in actions:
            undo = game.apply_action(state, action)
            score = self._evaluate(game, state, player_id)
            game.undo_action(state, undo)
            score = game.action_heuristic(state, player_id, action, score)

            if score > best_score:
                best_score = score
                best_action = action

        self._record(
            action=best_action,
            elapsed=time.perf_counter() - t0,
            selector_mode="heuristic_evaluator",
            forced_action=False,
            single_legal_action=len(actions) == 1,
            evaluated_actions=len(actions),
            best_score=best_score,
            **selection.metadata,
        )
        return best_action

    def _evaluate(self, game: Game, state: Any, player_id: int) -> float:
        if game.is_terminal(state):
            return game.rewards(state).get(player_id, 0.0)
        if self._evaluator is not None:
            return self._evaluator(game, state, player_id)
        return game.heuristic(state, player_id)

    def reset(self) -> None:
        self._last_stats = None

    def last_search_stats(self) -> SearchStats | None:
        return self._last_stats

    def _record(
        self,
        *,
        action: Any,
        elapsed: float,
        selector_mode: str,
        forced_action: bool,
        single_legal_action: bool,
        **extra: Any,
    ) -> None:
        self._last_stats = SearchStats(
            label=self.label,
            iterations=0,
            elapsed_sec=elapsed,
            principal_variation=[action] if action is not None else [],
            root_value=None,
            extra=search_metadata(
                algo="heuristic",
                selector_mode=selector_mode,
                forced_action=forced_action,
                single_legal_action=single_legal_action,
                **extra,
            ),
        )
