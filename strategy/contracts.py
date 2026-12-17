"""JSON fields added to raw SQLite rows and the public analysis documents."""

from typing import Any, Literal, NotRequired, TypedDict


class SeatData(TypedDict):
    models: dict[int, str]
    rewards: dict[int, float]
    instruments: dict[int, str]


class MatchData(SeatData):
    clean: bool
    state_metrics: dict[str, Any]


class DecisionData(SeatData):
    features: dict[str, Any]
    state: dict[str, Any]
    post_state: dict[str, Any]
    search: dict[str, Any]
    map_bin: str


class Evidence(TypedDict):
    question_key: str
    game_key: str
    player_count: int
    label: str
    status: str
    evidence_kind: str
    effect: float
    ci_low: float | None
    ci_high: float | None
    sample_size: int
    model_effects: dict[str, float]
    bias_score: float | None
    limitations: list[str]
    sensitivity: dict[str, Any]


class AnalysisResult(TypedDict):
    run: dict[str, Any]
    analysis_scope: Literal["campaign", "exploratory_filter"]
    summary: dict[str, Any]
    outcome_schema: dict[str, Any]
    outcomes: list[dict[str, Any]]
    executive_summary: dict[str, Any]
    representative_matches: list[dict[str, Any]]
    feature_schema: list[dict[str, Any]]
    initiative: list[dict[str, Any]]
    maps: dict[str, list[dict[str, Any]]]
    strategy_families: dict[str, Any]
    bias: dict[str, Any]
    claims: list[Evidence]
    recommendations: list[Evidence]
    finalization: NotRequired[dict[str, Any]]


class Comparison(TypedDict):
    game_key: str
    run_ids: list[str]
    runs: list[dict[str, Any]]
    initiative: list[dict[str, Any]]
    maps: dict[str, list[dict[str, Any]]]
    claims: list[dict[str, Any]]
