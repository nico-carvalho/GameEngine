"""Generic Monte Carlo Tree Search (MCTS) with UCT.

Works with any :class:`Game` implementation. Supports:

* UCB1 selection with a configurable exploration constant
* Random rollout policy (default) or a custom / game-provided policy
* Multi-player games
* Configurable iteration count and time budget
* Chance nodes: bucketed + expanded in the tree, single-draw in rollout
* Truncated rollouts with heuristic-derived rewards

Module layout (post docs/archive/REFACTOR.md M-C split)
------------------------------------------

``algorithms/mcts/search.py`` – public entry point (:class:`MCTSSearch`).
``algorithms/mcts/node.py``   – :class:`MCTSNode` tree node.
``algorithms/mcts/chance.py`` – chance-outcome helpers (tree + rollout).
``algorithms/mcts/rollout.py`` – :func:`rollout` + :class:`RolloutConfig`.

``MCTSNode`` is re-exported from this module for backward compatibility
(``from algorithms.mcts.search import MCTSNode`` keeps working).
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from math import ceil
from typing import Any

from algorithms.constants import (
    ADAPTIVE_CHECK_INTERVAL,
    MCTS_ROLLOUT_SAFETY_CAP,
    UCB_EXPLORATION_DEFAULT,
    first_adaptive_check,
)
from algorithms.mcts.chance import sample_chance_action, tree_chance_outcomes
from algorithms.mcts.node import MCTSNode
from algorithms.mcts.rollout import RolloutConfig, RolloutStats, rollout
from algorithms.search_metadata import search_metadata
from algorithms.search_result import ActionScore, SearchResult
from engine.action_policy import ActionPolicyMode, select_actions
from engine.game import Game

__all__ = ["MCTSNode", "MCTSSearch"]


class MCTSSearch:
    """Monte Carlo Tree Search engine.

    Args:
        iterations: Number of MCTS iterations (simulations).
        exploration: UCB1 exploration constant (typically sqrt(2) ≈ 1.41).
        time_limit_sec: Optional time budget (overrides ``iterations`` if set).
        rollout_policy: Custom rollout policy ``(game, state, rng) -> action``.
            If ``None``, falls back to ``game.default_rollout_policy()`` then
            to uniform random.
        max_rollout_depth: Hard cap on rollout steps (safety, in case a
            game gets stuck). Unrelated to the truncation knob below.
        rollout_truncation_depth: If > 0, cut the rollout after this many
            steps and return a value function or ``game.heuristic(state, p)``
            mapped from [-1, 1] to [0, 1]. Default ``0`` = play to terminal
            when no ``value_fn`` is supplied. With ``value_fn`` supplied, an
            explicit ``0`` evaluates the expanded leaf immediately. Set to
            ``-1`` to auto-adopt the per-game ``recommended_mcts_truncation``.
    """

    def __init__(
        self,
        iterations: int = 1000,
        exploration: float = UCB_EXPLORATION_DEFAULT,
        time_limit_sec: float | None = None,
        rollout_policy: Callable | None = None,
        value_fn: Callable[[Game, Any], dict[int, float]] | None = None,
        max_rollout_depth: int = MCTS_ROLLOUT_SAFETY_CAP,
        rollout_truncation_depth: int = 0,
        progressive_widening: bool = False,
        widening_alpha: float = 0.5,
        widening_base: float = 2.0,
        widening_min_children: int = 2,
        widening_threshold: int = 32,
        chance_outcome_mode: str = "exact",
        action_policy_mode: str = ActionPolicyMode.GUARDED,
        rollout_action_policy_mode: str | None = None,
        use_game_rollout_policy: bool = True,
        adaptive_stopping: bool = False,
        confidence_delta: float = 0.05,
        seed: int | None = None,
    ) -> None:
        if time_limit_sec is not None and time_limit_sec <= 0.0:
            raise ValueError("time_limit_sec must be > 0 when supplied")
        if iterations < 1 and time_limit_sec is None:
            raise ValueError("iterations must be >= 1 unless time_limit_sec is positive")
        self.iterations = iterations
        self.exploration = exploration
        self.time_limit_sec = time_limit_sec
        self.rollout_policy = rollout_policy
        self.value_fn = value_fn
        self.max_rollout_depth = max_rollout_depth
        self.rollout_truncation_depth = rollout_truncation_depth
        self.progressive_widening = progressive_widening
        self.widening_alpha = widening_alpha
        self.widening_base = widening_base
        self.widening_min_children = widening_min_children
        self.widening_threshold = widening_threshold
        self.action_policy_mode = action_policy_mode
        self.rollout_action_policy_mode = rollout_action_policy_mode or action_policy_mode
        self.use_game_rollout_policy = use_game_rollout_policy
        self.adaptive_stopping = adaptive_stopping
        self.confidence_delta = confidence_delta
        if chance_outcome_mode not in {"bucketed", "exact"}:
            raise ValueError("chance_outcome_mode must be 'bucketed' or 'exact'")
        self.chance_outcome_mode = chance_outcome_mode
        self._rng = random.Random(seed)

    def search(
        self,
        game: Game,
        state: Any,
        initial_root: MCTSNode | None = None,
        state_index: dict[Any, MCTSNode] | None = None,
        return_result: bool = False,
    ) -> Any | SearchResult:
        """Run MCTS from the current state and return the best action.

        ``initial_root`` / ``state_index`` enable tree reuse: callers
        (e.g. ``MCTSAgent(reuse_tree=True)``) may pass a previously-built
        subtree as the new root. When not provided, a fresh root is
        built. When ``state_index`` is given, each node visited during
        the search is indexed by ``game.state_key`` — the caller can
        then look up a descendant by its state key to seed the next
        search call.

        ``game.state_key`` is called directly (docs/archive/REFACTOR.md N3): the ABC
        default returns ``None`` when a game has no canonical state key,
        so no ``getattr`` / ``hasattr`` probing is required.
        """
        t0 = time.perf_counter()
        root_player = game.current_player(state)
        selection = select_actions(
            game,
            state,
            player_id=root_player,
            mode=self.action_policy_mode,
        )
        actions = selection.actions
        reported_actions = selection.full_actions if selection.equivalence_applied else actions
        if not actions:
            if return_result:
                return SearchResult(
                    chosen_action=None,
                    elapsed_sec=time.perf_counter() - t0,
                    metadata=search_metadata(
                        algo="mcts",
                        selector_mode="no_legal_action",
                        forced_action=False,
                        single_legal_action=False,
                        **selection.metadata,
                    ),
                )
            return None
        forced = selection.forced_action
        if forced is not None:
            if return_result:
                return SearchResult(
                    chosen_action=forced,
                    action_scores={
                        action: ActionScore(
                            action=action,
                            visits=1 if action == forced else 0,
                        )
                        for action in reported_actions
                    },
                    elapsed_sec=time.perf_counter() - t0,
                    node_count=1,
                    simulation_count=0,
                    root_value=None,
                    metadata=search_metadata(
                        algo="mcts",
                        selector_mode="forced_action",
                        forced_action=True,
                        single_legal_action=len(actions) == 1,
                        chance_outcome_mode=self.chance_outcome_mode,
                        rollout_truncation_depth=self.rollout_truncation_depth,
                        effective_rollout_truncation_depth=(
                            self._effective_rollout_truncation(game)
                        ),
                        leaf_value_source=self._leaf_value_source(game),
                        node_count=1,
                        **selection.metadata,
                    ),
                )
            return forced
        if len(actions) == 1:
            if return_result:
                action = actions[0]
                return SearchResult(
                    chosen_action=action,
                    action_scores={
                        candidate: ActionScore(
                            action=candidate,
                            visits=0,
                        )
                        for candidate in reported_actions
                    },
                    elapsed_sec=time.perf_counter() - t0,
                    node_count=1,
                    simulation_count=0,
                    root_value=None,
                    metadata=search_metadata(
                        algo="mcts",
                        selector_mode="single_legal_action",
                        forced_action=False,
                        single_legal_action=True,
                        chance_outcome_mode=self.chance_outcome_mode,
                        rollout_truncation_depth=self.rollout_truncation_depth,
                        effective_rollout_truncation_depth=(
                            self._effective_rollout_truncation(game)
                        ),
                        leaf_value_source=self._leaf_value_source(game),
                        node_count=1,
                        **selection.metadata,
                    ),
                )
            return actions[0]

        if initial_root is not None:
            # Reused subtree: we don't know the full untried-action list
            # because we threw away the original state that fed it. Top
            # up by intersecting with the current legal_actions.
            root = initial_root
            root.parent = None
            known = {c.action for c in root.children}
            missing = [a for a in actions if a not in known]
            if self.progressive_widening:
                missing = list(reversed(game.move_ordering(game, state, missing)))
            root.untried_actions = missing
            root.player_id = root_player
        else:
            root_actions = actions
            if self.progressive_widening:
                root_actions = list(reversed(game.move_ordering(game, state, list(actions))))
            root = MCTSNode(
                parent=None,
                action=None,
                player_id=root_player,
                untried_actions=root_actions,
            )

        if state_index is not None:
            key = game.tree_reuse_key(state)
            if key is not None:
                state_index[key] = root

        rollout_stats = RolloutStats()
        rollout_cfg = RolloutConfig(
            rng=self._rng,
            rollout_policy=self.rollout_policy,
            max_rollout_depth=self.max_rollout_depth,
            rollout_truncation_depth=self.rollout_truncation_depth,
            value_fn=self.value_fn,
            action_policy_mode=self.rollout_action_policy_mode,
            use_game_rollout_policy=self.use_game_rollout_policy,
            stats=rollout_stats,
        )
        effective_rollout_truncation_depth = self._effective_rollout_truncation(game)

        first_check = first_adaptive_check(self.iterations) if self.adaptive_stopping else None
        deadline = None
        if self.time_limit_sec:
            deadline = time.perf_counter() + self.time_limit_sec

        iteration = 0
        early_stopped = False
        while True:
            if deadline:
                if time.perf_counter() >= deadline:
                    break
            else:
                if iteration >= self.iterations:
                    break

            cloned = game.clone_state(state)
            node = self._select(game, cloned, root)
            node = self._expand(game, cloned, node)
            if state_index is not None and node is not root:
                key = game.tree_reuse_key(cloned)
                if key is not None and key not in state_index:
                    state_index[key] = node
            rewards = rollout(game, cloned, rollout_cfg)
            self._backpropagate(node, rewards)
            iteration += 1
            if (
                first_check is not None
                and iteration >= first_check
                and iteration % ADAPTIVE_CHECK_INTERVAL == 0
                and self._root_confident(root, root_player)
            ):
                early_stopped = True
                break

        if iteration == 0 and not root.children:
            action = actions[0]
            if return_result:
                return self._build_zero_simulation_fallback_result(
                    root=root,
                    legal_actions=reported_actions,
                    chosen_action=action,
                    elapsed_sec=time.perf_counter() - t0,
                    effective_rollout_truncation_depth=(effective_rollout_truncation_depth),
                    fallback_reason="time_budget_expired_before_expansion",
                    policy_metadata=selection.metadata,
                )
            return action

        action = self._best_child_action(game, state, root, root_player)
        if return_result:
            return self._build_search_result(
                root=root,
                legal_actions=reported_actions,
                root_player=root_player,
                chosen_action=action,
                elapsed_sec=time.perf_counter() - t0,
                simulations=iteration,
                rollout_stats=rollout_stats,
                effective_rollout_truncation_depth=effective_rollout_truncation_depth,
                policy_metadata=selection.metadata,
                early_stopped=early_stopped,
            )
        return action

    def _root_confident(self, root: MCTSNode, player_id: int) -> bool:
        if root.untried_actions or len(root.children) < 2:
            return False
        if any(child.visit_count < 2 for child in root.children):
            return False
        log_term = math.log(2.0 / max(self.confidence_delta, 1e-9))
        bounds = []
        for child in root.children:
            radius = math.sqrt(log_term / (2.0 * child.visit_count))
            value = child.average_reward(player_id)
            bounds.append((value - radius, value + radius, value))
        best_index = max(range(len(bounds)), key=lambda index: bounds[index][2])
        best_lower = bounds[best_index][0]
        return best_lower > max(
            upper for index, (_, upper, _) in enumerate(bounds) if index != best_index
        )

    def search_result(
        self,
        game: Game,
        state: Any,
        initial_root: MCTSNode | None = None,
        state_index: dict[Any, MCTSNode] | None = None,
    ) -> SearchResult:
        """Run MCTS and return root visits / Q values."""
        result = self.search(
            game,
            state,
            initial_root=initial_root,
            state_index=state_index,
            return_result=True,
        )
        assert isinstance(result, SearchResult)
        return result

    def _select(self, game: Game, state: Any, node: MCTSNode) -> MCTSNode:
        """Traverse the tree using UCB1 until reaching a leaf or unexpanded node.

        Chance nodes are traversed by sampling a child proportional to
        its declared probability. For uniform distributions this is
        equivalent to ``rng.choice``; for bucketed non-uniform
        distributions it is required for correctness — otherwise the
        search would weight a low-probability bucket (e.g. a singleton
        card value) as heavily as a high-probability one (e.g. 4 tiles
        of the same terrain+crown pattern).
        """
        while not game.is_terminal(state):
            if node.is_chance:
                previous_children = len(node.children)
                child = self._expand(game, state, node)
                if child is node:
                    return node
                if len(node.children) > previous_children:
                    return child
                node = child
                continue
            if node.untried_actions and self._can_expand(node):
                break
            if node.is_leaf:
                break
            if game.is_terminal(state):
                break
            parent_player = game.current_player(state)
            node = self._best_ucb_child(node, parent_player)
            game.apply_action_no_undo(state, node.action)
        return node

    def _expand(self, game: Game, state: Any, node: MCTSNode) -> MCTSNode:
        """Expand a node by adding one child.

        Chance expansion uses the configured outcome mode. Exact outcomes are
        the default; representative buckets are an explicit approximation.
        """
        if game.is_terminal(state):
            return node
        if node.is_chance:
            action = sample_chance_action(self._rng, list(node.chance_probs.items()))
            for existing in node.children:
                if existing.action == action:
                    game.apply_action_no_undo(state, action)
                    return existing
            node.untried_actions.remove(action)
        elif not self._can_expand(node):
            return node
        elif self.progressive_widening:
            action = node.untried_actions.pop()
        else:
            action = node.untried_actions.pop(self._rng.randrange(len(node.untried_actions)))
        game.apply_action_no_undo(state, action)

        is_terminal = game.is_terminal(state)
        is_chance = not is_terminal and game.is_chance_node(state)

        chance_probs: dict[Any, float] | None = None
        if is_chance:
            if self.chance_outcome_mode == "exact":
                outcomes = game.chance_outcomes(state)
            else:
                outcomes = tree_chance_outcomes(game, state)
            child_actions = [a for a, _ in outcomes]
            chance_probs = {a: p for a, p in outcomes}
        elif is_terminal:
            child_actions = []
        else:
            child_actions = select_actions(
                game,
                state,
                mode=self.rollout_action_policy_mode,
            ).actions
            if self.progressive_widening:
                child_actions = list(reversed(game.move_ordering(game, state, child_actions)))

        child = MCTSNode(
            parent=node,
            action=action,
            player_id=game.current_player(state) if not is_terminal else node.player_id,
            untried_actions=child_actions,
            is_chance=is_chance,
            chance_probs=chance_probs,
        )
        node.children.append(child)
        return child

    def _can_expand(self, node: MCTSNode) -> bool:
        if not node.untried_actions:
            return False
        if not self.progressive_widening:
            return True
        total_actions = len(node.children) + len(node.untried_actions)
        if total_actions <= self.widening_threshold:
            return True
        if not node.children:
            return True
        budget = max(
            self.widening_min_children,
            int(ceil(self.widening_base * ((node.visit_count + 1) ** self.widening_alpha))),
        )
        return len(node.children) < min(total_actions, budget)

    def _backpropagate(self, node: MCTSNode | None, rewards: dict[int, float]) -> None:
        """Propagate rewards up the tree."""
        while node is not None:
            node.visit_count += 1
            for player_id, reward in rewards.items():
                node.total_rewards[player_id] = node.total_rewards.get(player_id, 0.0) + reward
            node = node.parent

    def _best_ucb_child(self, node: MCTSNode, player_id: int) -> MCTSNode:
        best_score = float("-inf")
        best_child = node.children[0]
        for child in node.children:
            score = child.ucb1(player_id, self.exploration)
            if score > best_score:
                best_score = score
                best_child = child
        return best_child

    def _best_child_action(
        self,
        game: Game,
        state: Any,
        root: MCTSNode,
        player_id: int,
    ) -> Any:
        """Select the action of the most-visited child (robust policy)."""
        best_key = (-1, float("-inf"))
        best_action = None
        for child in root.children:
            reward = child.average_reward(player_id)
            key = (child.visit_count, reward)
            if key > best_key:
                best_key = key
                best_action = child.action
        return best_action

    def _build_search_result(
        self,
        *,
        root: MCTSNode,
        legal_actions: list,
        root_player: int,
        chosen_action: Any,
        elapsed_sec: float,
        simulations: int,
        rollout_stats: RolloutStats,
        effective_rollout_truncation_depth: int,
        policy_metadata: dict[str, Any] | None = None,
        early_stopped: bool = False,
    ) -> SearchResult:
        child_by_action = {child.action: child for child in root.children}
        scores: dict[Any, ActionScore] = {}
        for action in legal_actions:
            child = child_by_action.get(action)
            if child is None:
                scores[action] = ActionScore(action=action)
            else:
                scores[action] = ActionScore(
                    action=action,
                    value=child.average_reward(root_player),
                    visits=child.visit_count,
                )

        chosen_score = scores.get(chosen_action)
        root_coverage = len(root.children) / len(legal_actions) if legal_actions else 0.0
        return SearchResult(
            chosen_action=chosen_action,
            action_scores=scores,
            elapsed_sec=elapsed_sec,
            node_count=self._count_nodes(root),
            simulation_count=simulations,
            root_value=chosen_score.value if chosen_score is not None else None,
            metadata=search_metadata(
                algo="mcts",
                selector_mode="mcts",
                forced_action=False,
                single_legal_action=False,
                chance_outcome_mode=self.chance_outcome_mode,
                rollout_truncation_depth=self.rollout_truncation_depth,
                effective_rollout_truncation_depth=effective_rollout_truncation_depth,
                leaf_value_source=self._leaf_value_source_from_effective(
                    effective_rollout_truncation_depth
                ),
                node_count=self._count_nodes(root),
                progressive_widening=self.progressive_widening,
                adaptive_stopping=self.adaptive_stopping,
                early_stopped=early_stopped,
                zero_simulation_fallback=False,
                root_legal_coverage=root_coverage,
                rollout_avg_depth=rollout_stats.avg_depth,
                rollout_max_depth=rollout_stats.depth_max,
                chance_samples=rollout_stats.chance_samples,
                terminal_rollout_rate=rollout_stats.terminal_rate,
                truncation_rate=rollout_stats.truncation_rate,
                safety_cap_rollouts=rollout_stats.safety_cap_rollouts,
                extended_rollouts=rollout_stats.extended_rollouts,
                extension_plies=rollout_stats.extension_plies,
                **(policy_metadata or {}),
            ),
        )

    def _build_zero_simulation_fallback_result(
        self,
        *,
        root: MCTSNode,
        legal_actions: list,
        chosen_action: Any,
        elapsed_sec: float,
        effective_rollout_truncation_depth: int,
        fallback_reason: str,
        policy_metadata: dict[str, Any] | None = None,
    ) -> SearchResult:
        scores = {action: ActionScore(action=action, visits=0) for action in legal_actions}
        return SearchResult(
            chosen_action=chosen_action,
            action_scores=scores,
            elapsed_sec=elapsed_sec,
            node_count=self._count_nodes(root),
            simulation_count=0,
            root_value=None,
            metadata=search_metadata(
                algo="mcts",
                selector_mode="legal_fallback",
                forced_action=False,
                single_legal_action=False,
                chance_outcome_mode=self.chance_outcome_mode,
                rollout_truncation_depth=self.rollout_truncation_depth,
                effective_rollout_truncation_depth=effective_rollout_truncation_depth,
                leaf_value_source=self._leaf_value_source_from_effective(
                    effective_rollout_truncation_depth
                ),
                node_count=self._count_nodes(root),
                progressive_widening=self.progressive_widening,
                zero_simulation_fallback=True,
                fallback_reason=fallback_reason,
                root_legal_coverage=0.0,
                **(policy_metadata or {}),
            ),
        )

    def _count_nodes(self, root: MCTSNode) -> int:
        count = 1
        stack = list(root.children)
        while stack:
            node = stack.pop()
            count += 1
            stack.extend(node.children)
        return count

    def _effective_rollout_truncation(self, game: Game) -> int:
        if self.rollout_truncation_depth < 0:
            return game.recommended_mcts_truncation()
        return self.rollout_truncation_depth

    def _leaf_value_source(self, game: Game) -> str:
        return self._leaf_value_source_from_effective(self._effective_rollout_truncation(game))

    def _leaf_value_source_from_effective(self, effective_truncation: int) -> str:
        if self.value_fn is not None:
            return "custom_value_fn"
        if effective_truncation > 0:
            return "game.search_leaf_rewards_or_heuristic_fast"
        return "terminal_rollout"
