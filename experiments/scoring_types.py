"""Typed public data structures for agent scoring."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from agents.base import Agent
from engine.game import Game

if TYPE_CHECKING:
    from experiments.search_benchmarking import StatsPayload

AgentFactory = Callable[[Game, int], Agent]


@dataclass(frozen=True)
class ScoringSuite:
    """Small, named benchmark suite for fast agent scoring."""

    name: str
    games_per_opponent: int
    default_opponents: tuple[str, ...]
    opening_suite: str | None = None
    opening_limit: int | None = None
    min_clean_game_rate: float = 1.0
    min_avg_reward: float | None = None
    max_avg_decision_ms: float | None = None
    max_p95_decision_ms: float | None = None


@dataclass(frozen=True)
class ScoringCase:
    """One reproducible start position in a score suite."""

    index: int
    key: str
    opening: str | None = None
    opening_moves: tuple[Any, ...] = ()
    initial_state_factory: Callable[[Game], Any] | None = None

    def build_initial_state(self, game: Game) -> Any | None:
        if self.initial_state_factory is None:
            return None
        return self.initial_state_factory(game)


@dataclass(frozen=True)
class GateResult:
    """One scorecard gate with margin from threshold."""

    name: str
    passed: bool
    value: float | None
    threshold: float | None
    margin: float | None = None
    direction: str = ">="


@dataclass(frozen=True)
class ScoredGame:
    """JSON-friendly record for one executed score case."""

    seed: int
    candidate_seat: int
    opening: str | None
    opening_moves: list[Any]
    winner: int | None
    turns: int
    rewards: dict[int, float]
    candidate_reward: float
    candidate_rank: float
    candidate_top_reward: bool
    clean: bool
    abort_reason: str | None = None
    error: str | None = None
    terminal_reason: str | None = None
    state_metrics: dict[str, Any] = field(default_factory=dict)
    decision_count: int | None = None
    avg_decision_ms: float | None = None
    completed: bool | None = None
    score_eligible: bool | None = None
    termination_kind: str | None = None
    failed_seat: int | None = None


@dataclass(frozen=True)
class OpponentScore:
    """Candidate result against one opponent/filler model."""

    opponent: str
    candidate: str
    total_games: int
    wins: int
    losses: int
    draws: int
    avg_reward: float
    avg_rank: float
    top_reward_rate: float
    clean_game_rate: float
    avg_decision_ms: float
    p95_decision_ms: float
    abort_reasons: dict[str, int]
    last_search_stats: StatsPayload
    games: list[ScoredGame]
    effective_configuration: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Scorecard:
    """JSON-friendly result for one candidate across a suite."""

    game: str
    candidate: str
    suite: str
    profile: str
    seed: int
    num_players: int
    total_games: int
    wins: int
    losses: int
    draws: int
    avg_reward: float
    avg_rank: float
    top_reward_rate: float
    clean_game_rate: float
    avg_decision_ms: float
    p95_decision_ms: float
    reward_per_avg_decision_ms: float | None
    gates: list[GateResult]
    opponents: list[OpponentScore]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(gate.passed for gate in self.gates)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["passed"] = self.passed
        if self.metadata.get("metrics_version", 0) >= 2:
            if not self.metadata.get("decision_count"):
                payload["avg_decision_ms"] = payload["p95_decision_ms"] = None
                payload["reward_per_avg_decision_ms"] = None
            for row in payload["opponents"]:
                count = sum(game.get("decision_count") or 0 for game in row["games"])
                row["decision_count"] = count
                if not count:
                    row["avg_decision_ms"] = row["p95_decision_ms"] = None
        return payload


__all__ = [
    "AgentFactory",
    "GateResult",
    "OpponentScore",
    "Scorecard",
    "ScoredGame",
    "ScoringCase",
    "ScoringSuite",
]
