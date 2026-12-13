"""Bounded, cycle-safe refinement for the public Solitaire heuristic."""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agents.heuristic_agent import HeuristicAgent
from games.solitaire.state import SolitaireAction, SolitaireState
from games.solitaire.strategy import STOCK_FLOW_ACTIONS


@dataclass(frozen=True)
class _TTEntry:
    generation: int
    remaining_depth: int
    value: float
    best_action: SolitaireAction | None


class SolitaireHeuristicAgent(HeuristicAgent):
    """Greedy root policy refined by a small public-state look-ahead.

    Every legal root action is still scored by :class:`HeuristicAgent`.
    Descendants use Solitaire's search-only dominance rules, a canonical
    public tableau key, path-local cycle rejection, and a bounded LRU table.
    """

    def __init__(
        self,
        evaluator: Callable[..., float] | None = None,
        label: str | None = None,
        *,
        action_policy_mode: str = "guarded",
        depth: int = 2,
        branch_width: int = 6,
        max_nodes: int = 96,
        time_limit_sec: float = 0.025,
        table_size: int = 4096,
        continuation_weight: float = 0.55,
        override_margin: float = 0.30,
    ) -> None:
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if branch_width < 1 or max_nodes < 1 or table_size < 1:
            raise ValueError("branch_width, max_nodes, and table_size must be >= 1")
        if time_limit_sec <= 0:
            raise ValueError("time_limit_sec must be > 0")
        if not 0.0 <= continuation_weight <= 1.0:
            raise ValueError("continuation_weight must be between 0 and 1")
        if override_margin < 0.0:
            raise ValueError("override_margin must be >= 0")
        super().__init__(
            evaluator=evaluator,
            label=label or "Heuristic",
            action_policy_mode=action_policy_mode,
        )
        self.depth = depth
        self.branch_width = branch_width
        self.max_nodes = max_nodes
        self.time_limit_sec = time_limit_sec
        self.table_size = table_size
        self.continuation_weight = continuation_weight
        self.override_margin = override_margin
        self._generation = 0
        self._tt: OrderedDict[tuple, _TTEntry] = OrderedDict()
        self._nodes = 0
        self._tt_hits = 0
        self._tt_stores = 0
        self._cycles = 0
        self._deadline = 0.0

    def reset(self) -> None:
        super().reset()
        self._tt.clear()
        self._generation = 0

    def _refine_scored_choice(
        self,
        game: Any,
        state: SolitaireState,
        player_id: int,
        actions: list[SolitaireAction],
        action_scores: list[tuple[SolitaireAction, float]],
        action_context: Any,
    ) -> tuple[SolitaireAction, float, dict[str, Any]] | None:
        if len(actions) < 2 or not hasattr(game, "heuristic_lookahead_key"):
            return None
        score_by_action = dict(action_scores)

        self._generation += 1
        self._nodes = 0
        self._tt_hits = 0
        self._tt_stores = 0
        self._cycles = 0
        self._deadline = time.perf_counter() + self.time_limit_sec

        greedy = max(actions, key=lambda action: score_by_action[action])
        forced = game.heuristic_forced_action(state, player_id, actions)
        if forced is not None:
            return (
                forced,
                score_by_action[forced],
                {
                    "lookahead_forced_action": True,
                    "lookahead_table_entries": len(self._tt),
                },
            )
        if not game.heuristic_should_lookahead(state, greedy):
            return None
        path = {game.heuristic_lookahead_key(state)}
        refined: dict[SolitaireAction, float] = {}
        for action in actions:
            immediate = score_by_action[action]
            refined[action] = self._root_action_value(
                game,
                state,
                player_id,
                action,
                immediate,
                path,
            )
            if self._budget_exhausted():
                # Unvisited actions keep their exact greedy value, preserving a
                # safe fallback when a pathological position hits the cap.
                for remaining in actions:
                    refined.setdefault(remaining, score_by_action[remaining])
                break

        lookahead = max(actions, key=lambda action: refined[action])
        overridden = (
            lookahead != greedy and refined[lookahead] > refined[greedy] + self.override_margin
        )
        chosen = lookahead if overridden else greedy
        return (
            chosen,
            refined[chosen],
            {
                "lookahead_depth": self.depth,
                "lookahead_nodes": self._nodes,
                "lookahead_tt_hits": self._tt_hits,
                "lookahead_tt_stores": self._tt_stores,
                "lookahead_cycles": self._cycles,
                "lookahead_overrode_greedy": overridden,
                "lookahead_table_entries": len(self._tt),
                "lookahead_budget_exhausted": self._budget_exhausted(),
            },
        )

    def _root_action_value(
        self,
        game: Any,
        state: SolitaireState,
        player_id: int,
        action: SolitaireAction,
        immediate: float,
        path: set[tuple],
    ) -> float:
        if action.kind in STOCK_FLOW_ACTIONS or self.depth <= 1:
            return immediate
        undo = game.apply_action(state, action)
        try:
            child_key = game.heuristic_lookahead_key(state)
            if child_key in path:
                self._cycles += 1
                return -1.0
            if game.is_terminal(state):
                return float(game.terminal_utility(state, player_id))
            continuation, _ = self._search_state(
                game,
                state,
                player_id,
                self.depth - 1,
                path | {child_key},
            )
            weight = self.continuation_weight
            return (1.0 - weight) * immediate + weight * continuation
        finally:
            game.undo_action(state, undo)

    def _search_state(
        self,
        game: Any,
        state: SolitaireState,
        player_id: int,
        remaining_depth: int,
        path: set[tuple],
    ) -> tuple[float, bool]:
        self._nodes += 1
        if self._budget_exhausted():
            return game.heuristic_agent_value(state, player_id, self._evaluator), True
        if game.is_terminal(state):
            return game.terminal_utility(state, player_id), False

        position_key = game.heuristic_lookahead_key(state)
        tt_key = (position_key, remaining_depth)
        cached = self._tt.get(tt_key)
        if cached is not None and cached.generation == self._generation:
            self._tt.move_to_end(tt_key)
            self._tt_hits += 1
            return cached.value, False

        actions = list(game.legal_actions(state))
        if not actions:
            return -1.0, False
        forced = game.heuristic_forced_action(state, player_id, actions)
        propagate_forced = forced is not None and forced.kind not in STOCK_FLOW_ACTIONS
        if forced is not None:
            actions = [forced]
        else:
            actions = game.heuristic_lookahead_actions(state, actions)
            actions = actions[: self.branch_width]

        context = game.action_heuristic_context(state, player_id, actions)
        best_value = float("-inf")
        best_action = None
        encountered_cycle = False
        seen_children: set[tuple] = set()
        for action in actions:
            if self._budget_exhausted():
                break
            immediate = self._score_action(
                game,
                state,
                player_id,
                action,
                context,
            )
            undo = game.apply_action(state, action)
            try:
                child_key = game.heuristic_lookahead_key(state)
                if child_key in path:
                    self._cycles += 1
                    encountered_cycle = True
                    value = -1.0
                elif child_key in seen_children:
                    continue
                elif game.is_terminal(state):
                    value = game.terminal_utility(state, player_id)
                elif (
                    remaining_depth <= 1 and not propagate_forced
                ) or action.kind in STOCK_FLOW_ACTIONS:
                    value = immediate
                else:
                    continuation, child_cycle = self._search_state(
                        game,
                        state,
                        player_id,
                        remaining_depth if propagate_forced else remaining_depth - 1,
                        path | {child_key},
                    )
                    encountered_cycle = encountered_cycle or child_cycle
                    weight = self.continuation_weight
                    value = (1.0 - weight) * immediate + weight * continuation
                seen_children.add(child_key)
            finally:
                game.undo_action(state, undo)
            if value > best_value:
                best_value = value
                best_action = action

        if best_action is None:
            best_value = game.heuristic_agent_value(state, player_id, self._evaluator)
        if not encountered_cycle:
            self._store(tt_key, best_value, best_action, remaining_depth)
        return best_value, encountered_cycle

    def _score_action(
        self,
        game: Any,
        state: SolitaireState,
        player_id: int,
        action: SolitaireAction,
        context: Any,
    ) -> float:
        score = game.heuristic_action_score(
            state,
            player_id,
            action,
            self._evaluator,
            context,
        )
        if score is not None:
            return float(score)
        undo = game.apply_action(state, action)
        try:
            return float(game.heuristic_agent_value(state, player_id, self._evaluator))
        finally:
            game.undo_action(state, undo)

    def _store(
        self,
        key: tuple,
        value: float,
        action: SolitaireAction | None,
        remaining_depth: int,
    ) -> None:
        self._tt[key] = _TTEntry(
            generation=self._generation,
            remaining_depth=remaining_depth,
            value=value,
            best_action=action,
        )
        self._tt.move_to_end(key)
        self._tt_stores += 1
        while len(self._tt) > self.table_size:
            self._tt.popitem(last=False)

    def _budget_exhausted(self) -> bool:
        return self._nodes >= self.max_nodes or time.perf_counter() >= self._deadline


__all__ = ["SolitaireHeuristicAgent"]
