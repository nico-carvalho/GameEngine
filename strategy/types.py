"""Stable public types for the strategy-analysis subsystem."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum, StrEnum
from typing import Any, cast

from agents.profiles import INTERACTIVE
from strategy.contracts import Evidence


class EvidenceKind(StrEnum):
    # Preserve the published enum display used by existing callers.
    __str__ = Enum.__str__
    __format__ = Enum.__format__
    OBSERVED = "observed"
    PAIRED_OBSERVED = "paired_observed"
    STANDARDIZED = "standardized"
    CAUSAL_MODEL_RELATIVE = "causal_model_relative"
    SOLVER_BACKED = "solver_backed"


class ClaimStatus(StrEnum):
    __str__ = Enum.__str__
    __format__ = Enum.__format__
    EXPLORATORY = "exploratory"
    CORRELATIONAL = "correlational"
    MODEL_SENSITIVE = "model_sensitive"
    EVIDENCE_CONFLICT = "evidence_conflict"
    ROBUST = "robust"
    REJECTED = "rejected"


class FeatureVisibility(StrEnum):
    __str__ = Enum.__str__
    __format__ = Enum.__format__
    PUBLIC = "public"
    ACTOR_PRIVATE = "actor_private"
    OMNISCIENT_DIAGNOSTIC = "omniscient_diagnostic"


@dataclass(frozen=True)
class StrategyQuestion:
    key: str
    title: str
    description: str
    treatment_feature: str
    outcome: str = "win_share"
    practical_effect: float = 0.03


@dataclass(frozen=True)
class StrategyExperimentSpec:
    game_key: str
    player_counts: tuple[int, ...]
    model_keys: tuple[str, ...]
    games_per_configuration: int = 100
    seed: int = 42
    profile: str = "tournament"
    comparison_profiles: tuple[str, ...] = ()
    questions: tuple[str, ...] = ("initiative", "opening", "strategy_family")
    rotate_seats: bool = True
    holdout_fraction: float = 0.25
    determinization_worlds: int = INTERACTIVE.pimc_worlds
    max_turns: int = 10_000
    interventions: bool = True
    stopping_min_games: int = 30
    target_ci_half_width: float | None = None
    confirmatory_multiplier: float = 5.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "game_key", self.game_key.lower())
        object.__setattr__(self, "player_counts", tuple(self.player_counts))
        object.__setattr__(self, "model_keys", tuple(model.lower() for model in self.model_keys))
        object.__setattr__(self, "questions", tuple(self.questions))
        object.__setattr__(self, "profile", self.profile.lower())
        object.__setattr__(
            self,
            "comparison_profiles",
            tuple(profile.lower() for profile in self.comparison_profiles),
        )
        if not self.player_counts or any(value < 2 for value in self.player_counts):
            raise ValueError("strategy experiments require at least two players")
        if len(set(self.player_counts)) != len(self.player_counts):
            raise ValueError("player_counts must be unique")
        if not self.model_keys:
            raise ValueError("model_keys must not be empty")
        if len(set(self.model_keys)) != len(self.model_keys):
            raise ValueError("model_keys must be unique")
        profiles = (self.profile, *self.comparison_profiles)
        if len(set(profiles)) != len(profiles):
            raise ValueError("budget profiles must be unique")
        if self.games_per_configuration < 1:
            raise ValueError("games_per_configuration must be >= 1")
        if self.determinization_worlds < 1:
            raise ValueError("determinization_worlds must be >= 1")
        if self.max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if not 0.0 <= self.holdout_fraction < 1.0:
            raise ValueError("holdout_fraction must be in [0, 1)")
        if self.stopping_min_games < 2:
            raise ValueError("stopping_min_games must be >= 2")
        if self.target_ci_half_width is not None and self.target_ci_half_width <= 0:
            raise ValueError("target_ci_half_width must be positive")
        if self.confirmatory_multiplier < 1.0:
            raise ValueError("confirmatory_multiplier must be >= 1")
        if self.interventions and int(self.metadata.get("max_intervention_arms", 2)) < 2:
            raise ValueError("causal opening analysis requires at least two intervention arms")
        if self.game_key == "four_in_a_row" and "mcts" in self.model_keys:
            raise ValueError("4IR strategy analysis forbids standard MCTS; use mcts_trunc_8_fast")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> StrategyExperimentSpec:
        normalized = dict(payload)
        for key in ("player_counts", "model_keys", "questions", "comparison_profiles"):
            if key in normalized:
                normalized[key] = tuple(normalized[key])
        return cls(**normalized)


@dataclass(frozen=True)
class StrategyClaim:
    question_key: str
    game_key: str
    player_count: int
    label: str
    status: ClaimStatus
    evidence_kind: EvidenceKind
    effect: float
    ci_low: float | None
    ci_high: float | None
    sample_size: int
    model_effects: dict[str, float]
    bias_score: float | None
    limitations: tuple[str, ...] = ()
    sensitivity: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Evidence:
        payload = asdict(self)
        payload["status"] = self.status.value
        payload["evidence_kind"] = self.evidence_kind.value
        payload["limitations"] = list(self.limitations)
        return cast(Evidence, payload)


@dataclass
class DecisionEvent:
    match_id: str
    turn: int
    player_id: int
    agent_label: str
    phase: str
    action: Any
    action_family: str
    position_key: str
    legal_count: int
    legal_actions: list[Any]
    elapsed_sec: float
    state_features: dict[str, Any]
    post_state_features: dict[str, Any]
    action_features: dict[str, Any]
    search: dict[str, Any]


__all__ = [
    "ClaimStatus",
    "DecisionEvent",
    "EvidenceKind",
    "FeatureVisibility",
    "StrategyClaim",
    "StrategyExperimentSpec",
    "StrategyQuestion",
]


def artifact_versions(game_key: str) -> dict[str, int]:
    """Versions understood by current analysis and replay consumers."""
    from games.registry import make_game

    game = make_game(game_key)
    return {
        "rules": getattr(game, "rules_version", 1),
        "observation": getattr(game, "observation_version", 1),
        "action_codec": getattr(game, "action_codec_version", 1),
        "analysis": 5,
        "map_coordinates": 3,
        "partition": 3,
    }


def require_supported_run(run: dict, *, replay: bool = False) -> None:
    expected = artifact_versions(run["spec"]["game_key"])
    actual = run.get("provenance", {}).get("artifact_versions", {})
    keys = ("rules", "action_codec") if replay else tuple(expected)
    if not isinstance(actual, dict) or any(
        type(actual.get(key)) is not int or actual[key] != expected[key] for key in keys
    ):
        raise ValueError(
            "Unsupported historical artifact versions; archived data remains readable, but current analysis/replay requires a new compatible run"
        )
