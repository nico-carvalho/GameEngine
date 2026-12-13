"""Belief-sampled alpha-beta agent.

Sample K worlds from the game's belief model, score every root action in
each world with alpha-beta, then choose the action with the best
risk-adjusted aggregate value.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from typing import Any

from agents.base import Agent, SearchStats
from algorithms.minimax.search import ChanceSampling, alphabeta_root_scores
from algorithms.search_metadata import search_metadata
from algorithms.search_result import ActionScore, SearchResult
from engine.action_policy import select_actions
from engine.game import Game, GameType


class BeliefAlphaBetaAgent(Agent):
    """Alpha-beta over sampled information sets.

    Args:
        depth: Alpha-beta depth per sampled world.
        num_worlds: Number of belief worlds to sample.
        risk_lambda: Penalize high-variance actions by
            ``mean - risk_lambda * std``.
    """

    def __init__(
        self,
        depth: int = 2,
        num_worlds: int = 8,
        risk_lambda: float = 0.25,
        evaluator: Callable | None = None,
        move_ordering: Callable | None = None,
        sampling: ChanceSampling | None = None,
        use_transposition_table: bool = True,
        seed: int | None = None,
        label: str | None = None,
    ) -> None:
        if num_worlds < 1:
            raise ValueError("num_worlds must be >= 1")
        if risk_lambda < 0.0:
            raise ValueError("risk_lambda must be non-negative")
        super().__init__(label=label or f"BeliefAlphaBeta(d={depth},K={num_worlds})")
        self.depth = depth
        self.num_worlds = num_worlds
        self.risk_lambda = risk_lambda
        self.evaluator = evaluator
        self.move_ordering = move_ordering
        self.sampling = sampling
        self.use_transposition_table = use_transposition_table
        self._rng = random.Random(seed)
        self._last_stats: SearchStats | None = None
        self._last_result: SearchResult | None = None

    @property
    def handles_imperfect_information(self) -> bool:
        return True

    def reset(self) -> None:
        self._last_stats = None
        self._last_result = None

    def select_action(self, game: Game, state: Any) -> Any:
        t0 = time.perf_counter()
        root_player = game.current_player(state)
        selection = select_actions(
            game,
            state,
            player_id=root_player,
        )
        legal = selection.actions
        if not legal:
            self._record(None, 0.0, time.perf_counter() - t0, 0, {})
            return None
        if len(legal) == 1:
            action = legal[0]
            result = SearchResult(
                chosen_action=action,
                action_scores={action: ActionScore(action=action, visits=0)},
                elapsed_sec=time.perf_counter() - t0,
                metadata=search_metadata(
                    algo="belief_alphabeta",
                    selector_mode="single_legal_action",
                    forced_action=False,
                    single_legal_action=True,
                    depth=self.depth,
                    node_count=0,
                    num_worlds=self.num_worlds,
                    effective_num_worlds=0,
                    risk_lambda=self.risk_lambda,
                    samples_used=0,
                    chance_outcome_mode=_chance_outcome_mode(self.sampling),
                    leaf_value_source=_leaf_value_source(self.evaluator),
                    **selection.metadata,
                ),
            )
            self._last_result = result
            self._record(
                action,
                None,
                result.elapsed_sec,
                0,
                {"search_result": result, **result.metadata},
            )
            return action

        belief = game.belief_model(state, root_player)
        effective_num_worlds = (
            self.num_worlds if GameType.IMPERFECT_INFORMATION in game.game_type else 1
        )

        aggregates: dict[Any, dict[str, float]] = {
            action: {"w": 0.0, "wv": 0.0, "wv2": 0.0} for action in legal
        }
        node_count = 0
        samples_used = 0
        inner_search_mode = "alphabeta"

        for sample in belief.samples(effective_num_worlds, self._rng):
            world = sample.state
            weight = sample.weight if sample.weight > 0.0 else 1.0
            result = alphabeta_root_scores(
                game,
                world,
                depth=self.depth,
                evaluator=self.evaluator,
                move_ordering=self.move_ordering,
                sampling=self.sampling,
                use_transposition_table=self.use_transposition_table,
            )
            node_count += result.node_count
            if result.metadata.get("root_scores_complete") is False or any(
                action not in result.action_scores
                or result.action_scores[action].value is None
                or result.action_scores[action].bound != "exact"
                for action in legal
            ):
                continue
            samples_used += 1
            inner_search_mode = str(result.metadata.get("search_mode", inner_search_mode))

            for action in legal:
                score = result.action_scores.get(action)
                if score is None or score.value is None:
                    continue
                bucket = aggregates[action]
                value = score.value
                bucket["w"] += weight
                bucket["wv"] += weight * value
                bucket["wv2"] += weight * value * value

        action_scores: dict[Any, ActionScore] = {}
        means: dict[Any, float] = {}
        stds: dict[Any, float] = {}
        best_action = legal[0]
        best_score = float("-inf")

        for action in legal:
            bucket = aggregates[action]
            if bucket["w"] <= 0.0:
                action_scores[action] = ActionScore(action=action)
                continue
            mean = bucket["wv"] / bucket["w"]
            variance = max(0.0, bucket["wv2"] / bucket["w"] - mean * mean)
            std = math.sqrt(variance)
            risk_adjusted = mean - self.risk_lambda * std
            means[action] = mean
            stds[action] = std
            action_scores[action] = ActionScore(
                action=action,
                value=risk_adjusted,
                support_count=samples_used,
            )
            if risk_adjusted > best_score:
                best_score = risk_adjusted
                best_action = action

        elapsed = time.perf_counter() - t0
        result = SearchResult(
            chosen_action=best_action,
            action_scores=action_scores,
            elapsed_sec=elapsed,
            node_count=node_count,
            simulation_count=samples_used,
            root_value=best_score if best_score != float("-inf") else None,
            metadata=search_metadata(
                algo="belief_alphabeta",
                policy_semantics="action_values",
                teacher_version=2,
                selector_mode="belief_alphabeta",
                forced_action=False,
                single_legal_action=False,
                depth=self.depth,
                node_count=node_count,
                num_worlds=self.num_worlds,
                effective_num_worlds=effective_num_worlds,
                risk_lambda=self.risk_lambda,
                samples_used=samples_used,
                root_scores_complete=samples_used > 0 and len(means) == len(legal),
                inner_search_mode=inner_search_mode,
                maxn_beam_width=game.recommended_maxn_beam_width(),
                action_means=means,
                action_stds=stds,
                chance_outcome_mode=_chance_outcome_mode(self.sampling),
                leaf_value_source=_leaf_value_source(self.evaluator),
                **selection.metadata,
            ),
        )
        self._last_result = result
        self._record(
            best_action,
            result.root_value,
            elapsed,
            node_count,
            {
                "samples_used": samples_used,
                "search_result": result,
            },
        )
        return best_action

    def _record(
        self,
        action: Any,
        root_value: float | None,
        elapsed: float,
        node_count: int,
        extra: dict[str, Any],
    ) -> None:
        extra = dict(extra)
        algo = str(extra.pop("algo", "belief_alphabeta"))
        payload = search_metadata(
            algo=algo,
            selector_mode=extra.pop("selector_mode", "belief_alphabeta"),
            forced_action=extra.pop("forced_action", False),
            single_legal_action=extra.pop("single_legal_action", None),
            depth=int(extra.pop("depth", self.depth)),
            node_count=int(extra.pop("node_count", node_count)),
            chance_outcome_mode=extra.pop(
                "chance_outcome_mode",
                _chance_outcome_mode(self.sampling),
            ),
            leaf_value_source=extra.pop(
                "leaf_value_source",
                _leaf_value_source(self.evaluator),
            ),
            num_worlds=extra.pop("num_worlds", self.num_worlds),
            risk_lambda=extra.pop("risk_lambda", self.risk_lambda),
            **extra,
        )
        self._last_stats = SearchStats(
            label=self.label,
            iterations=int(extra.get("samples_used", self.num_worlds)),
            elapsed_sec=elapsed,
            principal_variation=[action] if action is not None else [],
            root_value=root_value,
            extra=payload,
        )

    def last_search_stats(self) -> SearchStats | None:
        return self._last_stats

    def last_search_result(self) -> SearchResult | None:
        return self._last_result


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
