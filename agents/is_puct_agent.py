"""Experimental information-set PUCT agent.

This agent samples hidden worlds from ``Game.belief_model`` and runs a
root PUCT policy over the public information state. It is deliberately
kept under the experimental ``is_puct`` key while the deeper tree merge
and neural-prior work mature.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from agents.base import Agent, SearchStats
from algorithms.constants import (
    ADAPTIVE_CHECK_INTERVAL,
    MCTS_ROLLOUT_SAFETY_CAP,
    UCB_EXPLORATION_DEFAULT,
    first_adaptive_check,
)
from algorithms.mcts.rollout import RolloutConfig, RolloutStats, rollout
from algorithms.search_guidance import GameSearchGuidance, SearchGuidance
from algorithms.search_metadata import search_metadata
from algorithms.search_result import ActionScore, SearchResult
from engine.action_policy import ActionPolicyMode, select_actions
from engine.belief import BeliefSample
from engine.game import Game, GameType


@dataclass
class _ISEdge:
    action: Any
    prior: float
    visits: int = 0
    total_weight: float = 0.0
    value_sums: dict[int, float] = field(default_factory=dict)
    availability: int = 0
    active: bool = False

    def q(self, player_id: int) -> float:
        if self.total_weight <= 0.0:
            return 0.5
        return self.value_sums.get(player_id, 0.0) / self.total_weight

    def update(self, rewards: dict[int, float], weight: float) -> None:
        self.visits += 1
        self.total_weight += weight
        for player_id, reward in rewards.items():
            self.value_sums[player_id] = self.value_sums.get(player_id, 0.0) + reward * weight


@dataclass
class _ISNode:
    key: Any
    player_id: int
    edges: dict[Any, _ISEdge]

    @property
    def visits(self) -> int:
        return sum(edge.visits for edge in self.edges.values())


class InformationSetPUCTAgent(Agent):
    """Belief-sampled PUCT using legal-information policy priors."""

    def __init__(
        self,
        iterations: int = 100,
        c_puct: float = UCB_EXPLORATION_DEFAULT,
        max_rollout_depth: int = MCTS_ROLLOUT_SAFETY_CAP,
        rollout_truncation_depth: int = -1,
        time_limit_sec: float | None = None,
        guidance: SearchGuidance | None = None,
        action_filter: Callable[[Game, Any, int, list[Any]], list[Any]] | None = None,
        particle_count: int = 32,
        progressive_widening: bool | None = None,
        adaptive_stopping: bool = False,
        confidence_delta: float = 0.05,
        seed: int | None = None,
        label: str | None = None,
    ) -> None:
        if iterations < 1:
            raise ValueError("iterations must be >= 1")
        if particle_count < 1:
            raise ValueError("particle_count must be >= 1")
        super().__init__(label=label or f"IS-PUCT(n={iterations})")
        self.iterations = iterations
        self.c_puct = c_puct
        self.max_rollout_depth = max_rollout_depth
        self.rollout_truncation_depth = rollout_truncation_depth
        self.time_limit_sec = time_limit_sec
        self.guidance = guidance or GameSearchGuidance()
        self.action_filter = action_filter
        self.particle_count = particle_count
        self.progressive_widening = progressive_widening
        self._progressive_widening_active = False
        self.adaptive_stopping = adaptive_stopping
        self.confidence_delta = confidence_delta
        self._rng = random.Random(seed)
        self._last_stats: SearchStats | None = None
        self._last_result: SearchResult | None = None
        self._tree: dict[Any, _ISNode] = {}
        self._particle_key: Any | None = None
        self._particles: list[BeliefSample[Any]] = []

    @property
    def handles_imperfect_information(self) -> bool:
        return True

    def reset(self) -> None:
        self._last_stats = None
        self._last_result = None
        self._tree = {}
        self._particle_key = None
        self._particles = []

    def select_action(self, game: Game, state: Any) -> Any:
        t0 = time.perf_counter()
        self._progressive_widening_active = (
            game.recommended_progressive_widening()
            if self.progressive_widening is None
            else self.progressive_widening
        )
        root_player = game.current_player(state)
        selection = select_actions(
            game,
            state,
            player_id=root_player,
            mode=ActionPolicyMode.GUARDED,
        )
        full_legal = selection.full_actions
        report_full_legal = selection.equivalence_applied and self.action_filter is None
        if not full_legal:
            self._record(None, None, 0, time.perf_counter() - t0, {})
            return None
        forced = selection.forced_action
        if forced is not None:
            legal = selection.actions
            priors = self._normalized_priors(game, state, root_player, legal)
            scores: dict[Any, ActionScore] = {
                action: ActionScore(
                    action=action,
                    visits=1 if action == forced else 0,
                    prior=priors[action],
                )
                for action in (full_legal if report_full_legal else legal)
            }
            elapsed = time.perf_counter() - t0
            result = SearchResult(
                chosen_action=forced,
                action_scores=scores,
                elapsed_sec=elapsed,
                simulation_count=0,
                metadata=search_metadata(
                    algo="is_puct",
                    selector_mode="forced_action",
                    forced_action=True,
                    single_legal_action=len(legal) == 1,
                    c_puct=self.c_puct,
                    rollout_truncation_depth=self.rollout_truncation_depth,
                    effective_rollout_truncation_depth=(self._effective_rollout_truncation(game)),
                    leaf_value_source=self._leaf_value_source(game),
                    chance_outcome_mode="sampled",
                    compatibility_mode=(GameType.IMPERFECT_INFORMATION not in game.game_type),
                    information_state_key=(
                        root_player,
                        game.information_state_key(state, root_player),
                    ),
                    **selection.metadata,
                ),
            )
            self._last_result = result
            self._record(
                forced,
                None,
                0,
                elapsed,
                {"search_result": result, **result.metadata},
            )
            return forced
        legal, root_filter_fallback = self._filtered_actions(
            game,
            state,
            root_player,
            full_legal,
        )
        if len(legal) == 1:
            action = legal[0]
            metadata = search_metadata(
                algo="is_puct",
                selector_mode="single_legal_action",
                forced_action=False,
                single_legal_action=True,
                action_filter=self.action_filter is not None,
                action_policy_mode=selection.mode,
                root_legal_count=len(full_legal),
                root_filtered_count=len(legal),
                root_filter_applied=len(legal) != len(full_legal),
                root_filter_fallback=root_filter_fallback,
                rollout_truncation_depth=self.rollout_truncation_depth,
                effective_rollout_truncation_depth=(self._effective_rollout_truncation(game)),
                leaf_value_source=self._leaf_value_source(game),
                chance_outcome_mode="sampled",
                compatibility_mode=(GameType.IMPERFECT_INFORMATION not in game.game_type),
            )
            result = SearchResult(
                chosen_action=action,
                action_scores={
                    candidate: ActionScore(action=candidate)
                    for candidate in (full_legal if report_full_legal else legal)
                },
                elapsed_sec=time.perf_counter() - t0,
                metadata=metadata,
            )
            self._last_result = result
            self._record(
                action,
                None,
                0,
                result.elapsed_sec,
                {"search_result": result, **metadata},
            )
            return action

        belief = game.belief_model(state, root_player)
        root_node = self._node_for_state(game, state, legal)
        particles = self._particle_bank(
            game,
            state,
            root_player,
            root_node.key,
            belief,
        )
        rollout_stats = RolloutStats()
        rollout_cfg = RolloutConfig(
            rng=self._rng,
            rollout_policy=None,
            max_rollout_depth=self.max_rollout_depth,
            rollout_truncation_depth=self.rollout_truncation_depth,
            value_fn=self.guidance.leaf_rewards,
            stats=rollout_stats,
        )

        first_check = first_adaptive_check(self.iterations) if self.adaptive_stopping else None
        deadline = None
        if self.time_limit_sec is not None:
            deadline = time.perf_counter() + self.time_limit_sec

        iteration = 0
        early_stopped = False
        selection_chance_samples = 0
        while iteration < self.iterations:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            sample = particles[iteration % len(particles)]
            world = game.clone_state(sample.state)
            path, chance_samples = self._select_path(game, world)
            selection_chance_samples += chance_samples
            rewards = rollout(game, world, rollout_cfg)
            weight = sample.weight if sample.weight > 0.0 else 1.0
            for edge in path:
                edge.update(rewards, weight)
            iteration += 1
            if (
                first_check is not None
                and iteration >= first_check
                and iteration % ADAPTIVE_CHECK_INTERVAL == 0
                and self._root_confident(root_node, legal, root_player)
            ):
                early_stopped = True
                break

        best_action = max(legal, key=lambda action: root_node.edges[action].visits)
        scores = {}
        score_actions = full_legal if report_full_legal else legal
        for action in score_actions:
            report_edge = root_node.edges.get(action)
            if report_edge is None:
                scores[action] = ActionScore(action=action)
                continue
            scores[action] = ActionScore(
                action=action,
                value=(report_edge.q(root_player) if report_edge.visits > 0 else None),
                visits=report_edge.visits,
                prior=report_edge.prior,
            )

        elapsed = time.perf_counter() - t0
        best_score = scores[best_action]
        root_coverage = (
            sum(1 for edge in root_node.edges.values() if edge.visits > 0) / len(legal)
            if legal
            else 0.0
        )
        result = SearchResult(
            chosen_action=best_action,
            action_scores=scores,
            elapsed_sec=elapsed,
            node_count=len(self._tree),
            simulation_count=root_node.visits,
            root_value=best_score.value,
            metadata=search_metadata(
                algo="is_puct",
                selector_mode="is_puct",
                forced_action=False,
                single_legal_action=False,
                timed_out=deadline is not None and iteration < self.iterations,
                node_count=len(self._tree),
                c_puct=self.c_puct,
                action_filter=self.action_filter is not None,
                action_policy_mode=selection.mode,
                root_legal_count=len(full_legal),
                root_filtered_count=len(legal),
                root_filter_applied=len(legal) != len(full_legal),
                root_filter_fallback=root_filter_fallback,
                information_state_key=root_node.key,
                tree_nodes=len(self._tree),
                progressive_widening=self._progressive_widening_active,
                adaptive_stopping=self.adaptive_stopping,
                early_stopped=early_stopped,
                particle_count=len(particles),
                particle_reuses=max(0, iteration - len(particles)),
                rollout_truncation_depth=self.rollout_truncation_depth,
                effective_rollout_truncation_depth=(self._effective_rollout_truncation(game)),
                leaf_value_source=self._leaf_value_source(game),
                chance_outcome_mode="sampled",
                compatibility_mode=(GameType.IMPERFECT_INFORMATION not in game.game_type),
                root_legal_coverage=root_coverage,
                rollout_avg_depth=rollout_stats.avg_depth,
                rollout_max_depth=rollout_stats.depth_max,
                chance_samples=rollout_stats.chance_samples + selection_chance_samples,
                terminal_rollout_rate=rollout_stats.terminal_rate,
                truncation_rate=rollout_stats.truncation_rate,
                safety_cap_rollouts=rollout_stats.safety_cap_rollouts,
                extended_rollouts=rollout_stats.extended_rollouts,
                extension_plies=rollout_stats.extension_plies,
            ),
        )
        self._last_result = result
        self._record(
            best_action,
            result.root_value,
            result.simulation_count,
            elapsed,
            {"search_result": result, **result.metadata},
        )
        return best_action

    def _node_for_state(
        self,
        game: Game,
        state: Any,
        legal: list[Any] | None = None,
    ) -> _ISNode:
        player_id = game.current_player(state)
        key = (player_id, game.information_state_key(state, player_id))
        node = self._tree.get(key)
        if node is not None:
            if legal is not None:
                missing = [action for action in legal if action not in node.edges]
                if missing:
                    priors = self._normalized_priors(game, state, player_id, legal)
                    for action in missing:
                        node.edges[action] = _ISEdge(
                            action=action,
                            prior=priors[action],
                        )
            return node
        actions = legal if legal is not None else list(game.legal_actions(state))
        priors = self._normalized_priors(game, state, player_id, actions)
        node = _ISNode(
            key=key,
            player_id=player_id,
            edges={action: _ISEdge(action=action, prior=priors[action]) for action in actions},
        )
        self._tree[key] = node
        return node

    def _select_path(self, game: Game, state: Any) -> tuple[list[_ISEdge], int]:
        path: list[_ISEdge] = []
        chance_samples = 0
        while not game.is_terminal(state):
            if game.is_chance_node(state):
                try:
                    action = game.sample_chance_action(state, self._rng)
                except ValueError:
                    break
                game.apply_action(state, action)
                chance_samples += 1
                continue

            legal = list(game.legal_actions(state))
            if not legal:
                break
            player_id = game.current_player(state)
            legal, _ = self._filtered_actions(game, state, player_id, legal)
            node = self._node_for_state(game, state, legal)
            legal_edges = {action: node.edges[action] for action in legal}
            for edge in legal_edges.values():
                edge.availability += 1
            if self._progressive_widening_active:
                self._activate_widened_edges(node, legal_edges)
                legal_edges = {action: edge for action, edge in legal_edges.items() if edge.active}
            # Defensive guard for any future game whose information key is
            # coarser than its exact legal set. Search only among actions
            # legal in this sampled world.
            edge = self._select_edge(
                _ISNode(key=node.key, player_id=node.player_id, edges=legal_edges)
            )
            game.apply_action(state, edge.action)
            path.append(edge)
            if edge.visits == 0:
                break
        return path, chance_samples

    def _filtered_actions(
        self,
        game: Game,
        state: Any,
        player_id: int,
        legal: list[Any],
    ) -> tuple[list[Any], bool]:
        if not legal:
            return legal, False
        selection = select_actions(
            game,
            state,
            player_id=player_id,
            legal_actions=legal,
            mode=ActionPolicyMode.FILTERED,
        )
        filtered = selection.actions
        fallback = selection.filter_fallback
        if self.action_filter is not None:
            filtered = list(self.action_filter(game, state, player_id, filtered))
        illegal = [action for action in filtered if action not in legal]
        if illegal:
            raise ValueError("IS-PUCT action_filter returned illegal action")
        if not filtered:
            return selection.actions, True
        deduped: list[Any] = []
        for action in filtered:
            if action not in deduped:
                deduped.append(action)
        return deduped, fallback

    def _select_edge(self, node: _ISNode) -> _ISEdge:
        best_edge = next(iter(node.edges.values()))
        best_score = float("-inf")
        for edge in node.edges.values():
            # Information-set actions are not necessarily legal in every
            # sampled world. Using their availability count avoids granting a
            # rarely available edge exploration pressure from unrelated worlds.
            sqrt_total = math.sqrt(edge.availability + 1.0)
            score = edge.q(node.player_id) + (
                self.c_puct * edge.prior * sqrt_total / (1 + edge.visits)
            )
            if score > best_score:
                best_score = score
                best_edge = edge
        return best_edge

    @staticmethod
    def _activate_widened_edges(
        node: _ISNode,
        legal_edges: dict[Any, _ISEdge],
    ) -> None:
        budget = max(2, int(2.0 * math.sqrt(node.visits + 1.0)))
        active_count = sum(1 for edge in legal_edges.values() if edge.active)
        if active_count >= min(budget, len(legal_edges)):
            return
        ranked = sorted(
            legal_edges.values(),
            key=lambda edge: (edge.active, edge.prior),
            reverse=True,
        )
        for edge in ranked[: min(budget, len(ranked))]:
            edge.active = True

    def _particle_bank(
        self,
        game: Game,
        state: Any,
        player_id: int,
        information_key: Any,
        belief: Any,
    ) -> list[BeliefSample[Any]]:
        """Return a reusable root bank without mutating stored particles."""
        if self._particle_key == information_key and self._particles:
            return self._particles
        count = 1
        if GameType.IMPERFECT_INFORMATION in game.game_type:
            count = min(self.iterations, self.particle_count)
        self._particles = [belief.sample_weighted(self._rng) for _ in range(count)]
        self._particle_key = information_key
        return self._particles

    def _root_confident(
        self,
        root: _ISNode,
        legal: list[Any],
        player_id: int,
    ) -> bool:
        edges = [root.edges[action] for action in legal]
        if len(edges) < 2 or any(edge.visits < 2 for edge in edges):
            return False
        log_term = math.log(2.0 / max(self.confidence_delta, 1e-9))
        bounds = []
        for edge in edges:
            radius = math.sqrt(log_term / (2.0 * edge.visits))
            value = edge.q(player_id)
            bounds.append((value - radius, value + radius, value))
        best_index = max(range(len(bounds)), key=lambda index: bounds[index][2])
        return bounds[best_index][0] > max(
            upper for index, (_, upper, _) in enumerate(bounds) if index != best_index
        )

    def _normalized_priors(
        self,
        game: Game,
        state: Any,
        root_player: int,
        legal: list[Any],
    ) -> dict[Any, float]:
        raw = self.guidance.priors(game, state, root_player, legal)
        priors = {action: max(0.0, float(raw.get(action, 0.0))) for action in legal}
        total = sum(priors.values())
        if total <= 0.0:
            p = 1.0 / len(legal)
            return {action: p for action in legal}
        return {action: prior / total for action, prior in priors.items()}

    def _record(
        self,
        action: Any,
        root_value: float | None,
        simulations: int,
        elapsed: float,
        extra: dict[str, Any],
    ) -> None:
        extra = dict(extra)
        algo = str(extra.pop("algo", "is_puct"))
        payload = search_metadata(
            algo=algo,
            selector_mode=extra.pop("selector_mode", "is_puct"),
            forced_action=extra.pop("forced_action", False),
            single_legal_action=extra.pop("single_legal_action", None),
            chance_outcome_mode=extra.pop("chance_outcome_mode", "sampled"),
            rollout_truncation_depth=extra.pop(
                "rollout_truncation_depth",
                self.rollout_truncation_depth,
            ),
            effective_rollout_truncation_depth=extra.pop(
                "effective_rollout_truncation_depth",
                None,
            ),
            leaf_value_source=extra.pop("leaf_value_source", None),
            node_count=extra.pop("node_count", None),
            timed_out=extra.pop("timed_out", None),
            c_puct=extra.pop("c_puct", self.c_puct),
            **extra,
        )
        self._last_stats = SearchStats(
            label=self.label,
            iterations=simulations or self.iterations,
            elapsed_sec=elapsed,
            principal_variation=[action] if action is not None else [],
            root_value=root_value,
            extra=payload,
        )

    def last_search_stats(self) -> SearchStats | None:
        return self._last_stats

    def last_search_result(self) -> SearchResult | None:
        return self._last_result

    def _leaf_value_source(self, game: Game) -> str:
        if self.guidance.leaf_rewards is not None:
            return "search_guidance"
        effective = (
            game.recommended_mcts_truncation()
            if self.rollout_truncation_depth < 0
            else self.rollout_truncation_depth
        )
        if effective > 0:
            return "game.search_leaf_rewards_or_heuristic_fast"
        return "terminal_rollout"

    def _effective_rollout_truncation(self, game: Game) -> int:
        if self.rollout_truncation_depth < 0:
            return game.recommended_mcts_truncation()
        return self.rollout_truncation_depth
