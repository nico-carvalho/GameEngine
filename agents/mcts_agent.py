"""MCTS agent: uses Monte Carlo Tree Search to select actions."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from agents.base import Agent, SearchStats
from algorithms.constants import (
    MCTS_ROLLOUT_SAFETY_CAP,
    UCB_EXPLORATION_DEFAULT,
)
from algorithms.mcts.search import MCTSNode, MCTSSearch
from algorithms.search_result import SearchResult
from algorithms.search_metadata import search_metadata
from engine.game import Game, GameType


class MCTSAgent(Agent):
    """Agent powered by Monte Carlo Tree Search.

    Args:
        iterations: Number of MCTS simulations per move.
        exploration: UCB1 exploration constant.
        time_limit_sec: Optional per-move time budget.
        rollout_policy: Custom rollout policy or None for random.
        max_rollout_depth: Hard cap on rollout length (safety).
        rollout_truncation_depth: If > 0, cut rollout after K steps and
            evaluate with ``game.heuristic``. This is the "MCTS with
            evaluator" trick (AlphaGo-style): for chance-heavy or
            long-horizon games, K random steps + heuristic is both
            faster *and* often stronger than K=∞ random-to-terminal
            rollouts because the heuristic gives a lower-variance signal.
            Default ``0`` = play to terminal.
        reuse_tree: When ``True``, cache the search tree between calls
            and try to promote the matching subtree on the next move.
            Requires the game to implement :meth:`Game.state_key`.
            **Refused by default on imperfect-information games** (C4
            in REFACTOR.md): reused subtrees can splice together trees
            from different sampled worlds. Pass
            ``allow_imperfect_reuse=True`` to opt in with eyes open.
        allow_imperfect_reuse: Escape hatch for the C4 check. Only
            meaningful when ``reuse_tree=True`` and the game is
            imperfect-information.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        iterations: int = 1000,
        exploration: float = UCB_EXPLORATION_DEFAULT,
        time_limit_sec: Optional[float] = None,
        rollout_policy: Optional[Callable] = None,
        value_fn: Optional[Callable[[Game, Any], Dict[int, float]]] = None,
        max_rollout_depth: int = MCTS_ROLLOUT_SAFETY_CAP,
        rollout_truncation_depth: int = 0,
        reuse_tree: bool = False,
        allow_imperfect_reuse: bool = False,
        progressive_widening: bool = False,
        chance_outcome_mode: str = "bucketed",
        seed: Optional[int] = None,
        label: Optional[str] = None,
    ) -> None:
        super().__init__(label=label or f"MCTS(n={iterations})")
        self.search = MCTSSearch(
            iterations=iterations,
            exploration=exploration,
            time_limit_sec=time_limit_sec,
            rollout_policy=rollout_policy,
            value_fn=value_fn,
            max_rollout_depth=max_rollout_depth,
            rollout_truncation_depth=rollout_truncation_depth,
            progressive_widening=progressive_widening,
            chance_outcome_mode=chance_outcome_mode,
            seed=seed,
        )
        self.iterations = iterations
        self.reuse_tree = reuse_tree
        self.allow_imperfect_reuse = allow_imperfect_reuse
        self._state_index: Optional[Dict[Any, MCTSNode]] = None
        self._last_stats: Optional[SearchStats] = None

    def reset(self) -> None:
        """Clear any cached tree state (called between matches)."""
        self._state_index = None
        self._last_stats = None

    def _check_tree_reuse_allowed(self, game: Game) -> bool:
        """Return ``True`` iff we may reuse a subtree for ``game``.

        Tree reuse on imperfect-information games is unsafe: the
        determinization layer may resample a different world between
        calls, so the reused subtree was built from different hidden
        state than the current one. Unless the caller explicitly opts
        in via ``allow_imperfect_reuse=True``, we fall back to a fresh
        tree every move (behaviourally identical to ``reuse_tree=False``).
        """
        if not self.reuse_tree:
            return False
        return not (
            GameType.IMPERFECT_INFORMATION in game.game_type
            and not self.allow_imperfect_reuse
        )

    def select_action(self, game: Game, state: Any) -> Any:
        import time
        t0 = time.perf_counter()

        if not self._check_tree_reuse_allowed(game):
            result = self.search.search_result(game, state)
            self._record_stats(result, game, state, t0)
            return result.chosen_action

        # Tree reuse path: index states during each search, then on the
        # next call look up the current state's key in the index to
        # retrieve the subtree already built at that node.
        key = game.state_key(state)
        initial_root: Optional[MCTSNode] = None
        if self._state_index is not None and key is not None:
            initial_root = self._state_index.get(key)
            if initial_root is not None:
                initial_root.parent = None

        self._state_index = {}
        result = self.search.search_result(
            game,
            state,
            initial_root=initial_root,
            state_index=self._state_index,
        )
        self._record_stats(result, game, state, t0, reused=initial_root is not None)
        return result.chosen_action

    def _record_stats(
        self,
        result: SearchResult,
        game: Game,
        state: Any,
        t0: float,
        reused: bool = False,
    ) -> None:
        """Populate ``_last_stats`` from the just-completed search.

        We don't recompute the root value (would require holding the
        root node); instead we report iteration count, wall time, and
        the chosen action as the PV head. The shell's "thinking"
        indicator uses this to display progress.
        """
        import time
        elapsed = time.perf_counter() - t0
        action = result.chosen_action
        pv: List[Any] = [action] if action is not None else []
        metadata = dict(result.metadata)
        algo = str(metadata.pop("algo", "mcts"))
        node_count = int(metadata.pop("node_count", result.node_count))
        extra = search_metadata(
            algo=algo,
            tree_reuse_enabled=self.reuse_tree,
            tree_reuse=bool(reused),
            node_count=node_count,
            **metadata,
        )
        extra["search_result"] = result
        self._last_stats = SearchStats(
            label=self.label,
            iterations=result.simulation_count,
            elapsed_sec=elapsed,
            principal_variation=pv,
            root_value=result.root_value,
            extra=extra,
        )

    def last_search_stats(self) -> Optional[SearchStats]:
        return self._last_stats
