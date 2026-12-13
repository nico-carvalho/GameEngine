"""Generic policy/value guidance for search.

This module is intentionally game-agnostic. Search algorithms can ask a
``SearchGuidance`` object for legal-action priors and leaf values without
knowing whether those numbers come from game heuristics, a neural model, or
some future hybrid.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from algorithms.constants import heuristic_to_reward
from engine.game import Game


class SearchGuidance(Protocol):
    """Policy/value interface consumed by guided search algorithms."""

    def priors(
        self,
        game: Game,
        state: Any,
        player_id: int,
        actions: list[Any],
    ) -> dict[Any, float]:
        """Return non-negative action priors over the provided legal actions."""
        ...

    def leaf_rewards(self, game: Game, state: Any) -> dict[int, float]:
        """Return per-player reward estimates for a non-terminal leaf."""
        ...


class GameSearchGuidance:
    """Default guidance backed by the generic ``Game`` hooks."""

    def priors(
        self,
        game: Game,
        state: Any,
        player_id: int,
        actions: list[Any],
    ) -> dict[Any, float]:
        return dict(game.policy_priors(state, player_id, actions))

    def leaf_rewards(self, game: Game, state: Any) -> dict[int, float]:
        rewards = game.search_leaf_rewards(state)
        if rewards is not None:
            return rewards
        return {
            player_id: heuristic_to_reward(game.heuristic_fast(state, player_id))
            for player_id in range(game.num_players)
        }


class TunedLeafGuidance(GameSearchGuidance):
    """Default policy priors plus an explicit config-backed leaf evaluator."""

    def __init__(self, leaf_rewards_fn: Callable[[Game, Any], dict[int, float]]) -> None:
        self._leaf_rewards_fn = leaf_rewards_fn

    def leaf_rewards(self, game: Game, state: Any) -> dict[int, float]:
        return self._leaf_rewards_fn(game, state)
