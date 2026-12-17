from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from engine.game import Game
from strategy.types import FeatureVisibility, StrategyQuestion


class StrategyGameAdapter(ABC):
    game_key: str
    default_max_arms = 16

    def treatment_labels(self, game: Game, state: Any, actor: int, action: Any) -> list[str]:
        features = self.action_features(game, state, actor, action)
        return self.opening_labels(
            self.action_bin(game, state, actor, action),
            str(features.get("family", "other")),
            features,
        )

    def opening_labels(self, map_bin: str, family: str, features: dict[str, Any]) -> list[str]:
        return [map_bin, f"family:{family}"]

    def response_arms(
        self, game: Game, openings: dict[str, Any]
    ) -> list[tuple[str, str, tuple[Any, ...]]]:
        return []

    def reply_label(self, first: dict[str, Any], reply: dict[str, Any]) -> str:
        return f"response:{first['map_bin']}>{reply['map_bin']}"

    def plain_label(self, treatment: str, player_count: int) -> str:
        return treatment.replace("_", " ")

    @abstractmethod
    def state_features(self, game: Game, state: Any, actor: int) -> dict[str, Any]: ...

    @abstractmethod
    def action_features(
        self, game: Game, state: Any, actor: int, action: Any
    ) -> dict[str, Any]: ...

    def action_family(self, game: Game, state: Any, actor: int, action: Any) -> str:
        return str(self.action_features(game, state, actor, action).get("family", "other"))

    def phase(self, state: Any) -> str:
        phase = getattr(state, "phase", None)
        return str(getattr(phase, "value", phase or "play"))

    def position_key(self, game: Game, state: Any, actor: int) -> str:
        key = game.information_state_key(state, actor)
        return repr(key)

    def action_bin(self, game: Game, state: Any, actor: int, action: Any) -> str:
        features = self.action_features(game, state, actor, action)
        return str(features.get("map_bin", features.get("family", "other")))

    def questions(self) -> tuple[StrategyQuestion, ...]:
        return (
            StrategyQuestion(
                "initiative", "Initiative advantage", "Who benefits from acting first?", "seat"
            ),
            StrategyQuestion(
                "opening", "Opening map", "Which opening families improve outcomes?", "map_bin"
            ),
            StrategyQuestion(
                "strategy_family",
                "Strategy family",
                "Which high-level action families succeed?",
                "family",
            ),
        )

    def feature_visibility(self) -> dict[str, FeatureVisibility]:
        return {}

    @staticmethod
    def safe_action(action: Any) -> Any:
        if hasattr(action, "path") and hasattr(action, "captures"):
            return {
                "path": StrategyGameAdapter.safe_action(action.path),
                "captures": StrategyGameAdapter.safe_action(action.captures),
            }
        if isinstance(action, tuple):
            return [StrategyGameAdapter.safe_action(value) for value in action]
        if isinstance(action, list):
            return [StrategyGameAdapter.safe_action(value) for value in action]
        if hasattr(action, "to_tuple"):
            return StrategyGameAdapter.safe_action(action.to_tuple())
        try:
            json.dumps(action)
            return action
        except TypeError:
            return repr(action)
