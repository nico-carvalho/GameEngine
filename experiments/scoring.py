"""Public facade for the modular agent scoring framework.

The concrete pieces live in small modules:

* ``scoring_types`` defines the JSON-friendly scorecard model.
* ``scoring_suites`` owns named suites and deterministic case generation.
* ``scoring_agents`` adapts registered model keys into agent factories.
* ``scoring_runner`` executes matches and rotates the candidate through seats.

Keeping this module as a facade preserves existing imports while making the
framework easier to extend for new games, agents, and promotion workflows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace

from experiments.scoring_agents import keyed_agent_factory
from experiments.scoring_runner import score_agent_factories as _run_score_agent_factories
from experiments.scoring_suites import (
    SCORING_SUITES,
    build_scoring_cases,
    get_scoring_suite,
    override_suite,
)
from experiments.scoring_types import (
    AgentFactory,
    GateResult,
    OpponentScore,
    Scorecard,
    ScoredGame,
    ScoringCase,
    ScoringSuite,
)
from experiments.search_benchmarking import MATRIX_PROFILES, diagnostic_models_in
from games.registry import get_game_spec


def score_agent_keys(
    *,
    game_key: str,
    candidate_key: str,
    opponent_keys: Sequence[str] | None = None,
    suite_name: str = "fast",
    profile_name: str = "tiny",
    seed: int = 0,
    num_players: int | None = None,
    max_turns: int = 10_000,
    pimc_worlds: int = 1,
    rl_checkpoint_dir: str = "checkpoints",
    max_avg_decision_ms: float | None = None,
    max_p95_decision_ms: float | None = None,
    opening_suite: str | None = None,
    opening_limit: int | None = None,
    games_per_opponent: int | None = None,
    alphabeta_time_limit_sec: float | None = None,
) -> Scorecard:
    """Score one registered candidate key against registered opponents."""

    suite = override_suite(
        get_scoring_suite(suite_name),
        opening_suite=opening_suite,
        opening_limit=opening_limit,
        games_per_opponent=games_per_opponent,
    )
    profile = replace(
        MATRIX_PROFILES[profile_name], alphabeta_time_limit_sec=alphabeta_time_limit_sec
    )
    if pimc_worlds < 1 or max_turns < 1:
        raise ValueError("pimc_worlds and max_turns must be positive")
    resolved_players = _resolve_num_players(game_key, num_players)
    requested_opponents = tuple(opponent_keys) if opponent_keys else suite.default_opponents
    opponents = () if resolved_players == 1 else requested_opponents
    candidate_factory = keyed_agent_factory(
        candidate_key,
        profile=profile,
        rl_checkpoint_dir=rl_checkpoint_dir,
    )
    opponent_factories = {
        key: keyed_agent_factory(
            key,
            profile=profile,
            rl_checkpoint_dir=rl_checkpoint_dir,
        )
        for key in opponents
    }
    diagnostic_models = _diagnostic_models(
        [candidate_key, *opponents],
    )
    promotion_eligible = (
        suite.name == "promotion" and profile_name != "tiny" and not diagnostic_models
    )
    return score_agent_factories(
        game_key=game_key,
        candidate_label=candidate_key,
        candidate_factory=candidate_factory,
        opponent_factories=opponent_factories,
        suite=suite,
        profile_name=profile_name,
        seed=seed,
        num_players=resolved_players,
        max_turns=max_turns,
        pimc_worlds=pimc_worlds,
        max_avg_decision_ms=max_avg_decision_ms,
        max_p95_decision_ms=max_p95_decision_ms,
        ignored_opponent_keys=requested_opponents if resolved_players == 1 else (),
        integrity_metadata={
            "requested_profile": asdict(profile),
            "requested_num_players": num_players,
            "diagnostic_models_included": bool(diagnostic_models),
            "diagnostic_models": diagnostic_models,
            "promotion_eligible": promotion_eligible,
        },
    )


def score_agent_factories(
    *,
    game_key: str,
    candidate_label: str,
    candidate_factory: AgentFactory,
    opponent_factories: Mapping[str, AgentFactory],
    suite: ScoringSuite,
    profile_name: str,
    seed: int,
    max_turns: int,
    pimc_worlds: int,
    num_players: int | None = None,
    max_avg_decision_ms: float | None = None,
    max_p95_decision_ms: float | None = None,
    ignored_opponent_keys: Sequence[str] | None = None,
    integrity_metadata: dict[str, object] | None = None,
) -> Scorecard:
    """Score custom factories using the same public suite semantics as keys."""

    resolved_players = _resolve_num_players(game_key, num_players)
    cases = build_scoring_cases(game_key, suite)
    return _run_score_agent_factories(
        game_key=game_key,
        candidate_label=candidate_label,
        candidate_factory=candidate_factory,
        opponent_factories=opponent_factories,
        suite=suite,
        cases=cases,
        profile_name=profile_name,
        seed=seed,
        num_players=resolved_players,
        max_turns=max_turns,
        pimc_worlds=pimc_worlds,
        max_avg_decision_ms=max_avg_decision_ms,
        max_p95_decision_ms=max_p95_decision_ms,
        ignored_opponent_keys=ignored_opponent_keys,
        integrity_metadata=integrity_metadata,
    )


def _resolve_num_players(game_key: str, num_players: int | None) -> int:
    spec = get_game_spec(game_key)
    resolved = spec.default_players if num_players is None else num_players
    if resolved < spec.min_players or resolved > spec.max_players:
        raise ValueError(
            f"{spec.display_name} supports {spec.min_players}-{spec.max_players} "
            f"players (got num_players={resolved})."
        )
    if not spec.takes_num_players and resolved != spec.default_players:
        raise ValueError(
            f"{spec.display_name} only supports {spec.default_players} players "
            f"(got num_players={resolved})."
        )
    return resolved


def _diagnostic_models(model_keys: Sequence[str]) -> list[str]:
    return diagnostic_models_in(tuple(model_keys))


__all__ = [
    "AgentFactory",
    "GateResult",
    "OpponentScore",
    "SCORING_SUITES",
    "Scorecard",
    "ScoredGame",
    "ScoringCase",
    "ScoringSuite",
    "build_scoring_cases",
    "get_scoring_suite",
    "override_suite",
    "score_agent_factories",
    "score_agent_keys",
]
