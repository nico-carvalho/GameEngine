"""Decision observer that turns match callbacks into safe strategy events."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

from agents.base import SearchStats
from engine.environment import MatchResult
from engine.game import Game
from strategy.adapters.base import StrategyGameAdapter
from strategy.store import StrategyStore
from strategy.types import DecisionEvent


class DecisionObserver:
    def __init__(
        self,
        *,
        match_id: str,
        store: StrategyStore,
        adapter: StrategyGameAdapter,
        model_by_seat: dict[int, str],
    ) -> None:
        self.match_id = match_id
        self.store = store
        self.adapter = adapter
        self.model_by_seat = model_by_seat

    def on_match_start(self, game: Game, state: Any, agent_labels: dict[int, str]) -> None:
        del game, state, agent_labels

    def on_decision(
        self,
        game: Game,
        state: Any,
        turn: int,
        player_id: int,
        action: Any,
        legal_actions: list[Any],
        elapsed_sec: float,
        search_stats: SearchStats | None,
    ) -> None:
        state_features = self.adapter.state_features(game, state, player_id)
        action_features = self.adapter.action_features(game, state, player_id, action)
        post_state = game.clone_state(state)
        game.apply_action(post_state, action)
        post_state_features = self.adapter.state_features(game, post_state, player_id)
        event = DecisionEvent(
            match_id=self.match_id,
            turn=turn,
            player_id=player_id,
            agent_label=self.model_by_seat[player_id],
            phase=self.adapter.phase(state),
            action=self.adapter.safe_action(action),
            action_family=str(action_features.get("family", "other")),
            position_key=self.adapter.position_key(game, state, player_id),
            legal_count=len(legal_actions),
            legal_actions=[self.adapter.safe_action(item) for item in legal_actions],
            elapsed_sec=elapsed_sec,
            state_features=state_features,
            post_state_features=post_state_features,
            action_features=action_features,
            search=_safe_search_stats(search_stats, action),
        )
        self.store.add_decision(event)

    def on_chance(self, game: Game, state: Any, turn: int, action: Any) -> None:
        del game, state
        self.store.add_chance(self.match_id, turn, self.adapter.safe_action(action))

    def on_match_end(self, game: Game, state: Any, result: MatchResult) -> None:
        del game, state
        self.store.complete_match(self.match_id, result)


def _safe_search_stats(stats: SearchStats | None, chosen_action: Any) -> dict[str, Any]:
    if stats is None:
        return {}
    extra = {key: _coerce(value) for key, value in stats.extra.items() if key != "search_result"}
    payload = {
        "label": stats.label,
        "iterations": stats.iterations,
        "elapsed_sec": stats.elapsed_sec,
        "root_value": stats.root_value,
        "principal_variation": _coerce(stats.principal_variation),
        "extra": extra,
    }
    result = stats.extra.get("search_result")
    if result is not None:
        scores = [
            {
                "action": _coerce(score.action),
                "value": score.value,
                "visits": score.visits,
                "support_count": score.support_count,
                "prior": score.prior,
                "bound": score.bound,
            }
            for score in getattr(result, "action_scores", {}).values()
        ]
        payload["action_scores"] = scores
        chosen = _coerce(chosen_action)
        chosen_values = [
            item["value"]
            for item in scores
            if item["action"] == chosen and item["value"] is not None
        ]
        values = [item["value"] for item in scores if item["value"] is not None]
        complete = result.metadata.get("root_scores_complete", False) and not result.metadata.get(
            "timed_out", False
        )
        payload["root_scores_complete"] = complete
        payload["estimated_regret"] = (
            max(values) - chosen_values[0]
            if complete and values and chosen_values and all(s["bound"] == "exact" for s in scores)
            else None
        )
    return payload


def _coerce(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return _coerce(asdict(value))
    if isinstance(value, dict):
        return {str(key): _coerce(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_coerce(item) for item in value]
    if hasattr(value, "to_tuple"):
        return _coerce(value.to_tuple())
    if hasattr(value, "path") and hasattr(value, "captures"):
        return {"path": _coerce(value.path), "captures": _coerce(value.captures)}
    return repr(value)


__all__ = ["DecisionObserver"]
