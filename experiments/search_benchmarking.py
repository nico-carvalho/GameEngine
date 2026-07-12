"""Shared search-agent benchmark configuration.

The profiling and fair-benchmark CLIs both need to construct the same
families of search agents with small budget profiles. Keeping that
construction here avoids per-CLI drift, especially for experimental
variants such as truncated-rollout MCTS and progressive-widening MCTS.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from agents.base import Agent, SearchStats
from agents.belief_alphabeta_agent import BeliefAlphaBetaAgent
from agents.defaults import TOURNAMENT, VALID_AGENT_KEYS
from agents.is_puct_agent import InformationSetPUCTAgent
from agents.mcts_agent import MCTSAgent
from agents.model_catalog import model_keys
from agents.tree_search_agent import AlphaBetaAgent
from algorithms.constants import FAST_SEARCH_TIME_LIMIT_SEC
from engine.game import Game

TRUNCATED_ROLLOUT_DEPTHS = {"mcts_trunc_8_fast": 8}
TRUNCATED_ROLLOUT_ITERATIONS: dict[str, int] = {}


@dataclass(frozen=True)
class SearchBenchmarkProfile:
    """Budget bundle for fair search benchmark and profiler agents."""

    name: str
    games: int
    mcts_iterations: int
    alphabeta_depth_offset: int
    belief_worlds: int
    rollout_truncation_depth: int
    mcts_time_limit_sec: float | None = None


@dataclass(frozen=True)
class ISPuctGameProfile:
    iterations: int
    rollout_truncation_depth: int
    c_puct: float | None = None


MATRIX_PROFILES: dict[str, SearchBenchmarkProfile] = {
    "tiny": SearchBenchmarkProfile(
        name="tiny",
        games=1,
        mcts_iterations=5,
        alphabeta_depth_offset=-1,
        belief_worlds=1,
        rollout_truncation_depth=-1,
    ),
    "default": SearchBenchmarkProfile(
        name="default",
        games=1,
        mcts_iterations=50,
        alphabeta_depth_offset=0,
        belief_worlds=2,
        rollout_truncation_depth=-1,
    ),
    "strong": SearchBenchmarkProfile(
        name="strong",
        games=1,
        mcts_iterations=150,
        alphabeta_depth_offset=1,
        belief_worlds=4,
        rollout_truncation_depth=-1,
    ),
}

TOURNAMENT_SEARCH_PROFILE = SearchBenchmarkProfile(
    name="tournament",
    games=1,
    mcts_iterations=TOURNAMENT.mcts_iterations,
    alphabeta_depth_offset=0,
    belief_worlds=8,
    rollout_truncation_depth=-1,
)

CORE_SEARCH_MODEL_KEYS = model_keys(category="core_search")
EXPERIMENTAL_SEARCH_MODEL_KEYS = model_keys(category="experimental")
DIAGNOSTIC_SEARCH_MODEL_KEYS = model_keys(category="diagnostic")
RULES_SEARCH_MODEL_KEYS = model_keys(category="rules")
DEPRECATED_SEARCH_MODEL_KEYS = tuple(
    key for key in model_keys() if key not in model_keys(include_deprecated=False)
)

MATRIX_MODEL_KEYS = (
    CORE_SEARCH_MODEL_KEYS + EXPERIMENTAL_SEARCH_MODEL_KEYS + DIAGNOSTIC_SEARCH_MODEL_KEYS
)


def _unique(keys: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(keys))


def search_model_keys(*, include_deprecated: bool = True) -> tuple[str, ...]:
    """Return every key buildable by ``build_search_benchmark_agent``."""

    keys = MATRIX_MODEL_KEYS + RULES_SEARCH_MODEL_KEYS
    if include_deprecated:
        keys += DEPRECATED_SEARCH_MODEL_KEYS
    return _unique(keys)


def scoring_model_keys(*, include_deprecated: bool = True) -> tuple[str, ...]:
    """Return every key accepted by the scoring framework."""

    return _unique(search_model_keys(include_deprecated=include_deprecated) + VALID_AGENT_KEYS)


def diagnostic_model_keys(*, include_deprecated: bool = True) -> tuple[str, ...]:
    """Return model keys that must be explicitly marked diagnostic."""

    keys = DIAGNOSTIC_SEARCH_MODEL_KEYS
    if include_deprecated:
        keys += DEPRECATED_SEARCH_MODEL_KEYS
    return _unique(keys)


def diagnostic_models_in(model_keys: list[str] | tuple[str, ...]) -> list[str]:
    """Return sorted diagnostic keys from ``model_keys``."""

    diagnostic = set(diagnostic_model_keys())
    return sorted({key for key in model_keys if key in diagnostic})


def validate_model_keys(
    keys: list[str] | tuple[str, ...],
    *,
    valid_keys: tuple[str, ...],
    include_diagnostics: bool,
) -> None:
    """Validate model keys against one shared source of truth."""

    valid = set(valid_keys)
    diagnostic = set(diagnostic_model_keys())
    for key in keys:
        if key not in valid:
            known = ", ".join(sorted(valid))
            raise ValueError(f"unknown model key: {key}; known: {known}")
        if key in diagnostic and not include_diagnostics:
            raise ValueError(f"{key!r} is diagnostic-only; pass --include-diagnostics to use it")


PROFILE_MODEL_KEYS = model_keys(category="profile")
IS_PUCT_GAME_PROFILES: dict[str, dict[str, ISPuctGameProfile]] = {}


def alphabeta_depth_for_profile(game: Game, profile: SearchBenchmarkProfile) -> int:
    """Return the safe alpha-beta depth for one benchmark profile."""

    return max(1, game.recommended_alphabeta_depth() + profile.alphabeta_depth_offset)


def build_search_benchmark_agent(
    model_key: str,
    *,
    game: Game,
    profile: SearchBenchmarkProfile,
    seed: int,
    depth: int | None = None,
    reuse_tree: bool = False,
    rl_checkpoint_dir: str | Path = "checkpoints",
) -> Agent:
    """Construct one benchmark/profiler agent by canonical model key."""

    if model_key not in search_model_keys():
        known = ", ".join(search_model_keys())
        raise ValueError(f"unknown search model key: {model_key}; known: {known}")

    search_depth = depth if depth is not None else alphabeta_depth_for_profile(game, profile)
    if model_key == "random":
        from agents.defaults import make_random

        return make_random(label="Random", seed=seed)
    if model_key == "heuristic":
        from agents.defaults import make_heuristic

        return make_heuristic(game=game, label="Heuristic")
    if model_key == "alphabeta":
        return AlphaBetaAgent(
            depth=search_depth,
            use_transposition_table=True,
            label=f"AlphaBeta(d={search_depth})",
        )
    if model_key == "belief_alphabeta":
        return BeliefAlphaBetaAgent(
            depth=search_depth,
            num_worlds=profile.belief_worlds,
            use_transposition_table=True,
            seed=seed,
            label=f"BeliefAlphaBeta(d={search_depth},K={profile.belief_worlds})",
        )
    if model_key == "mcts":
        return MCTSAgent(
            iterations=profile.mcts_iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            rollout_truncation_depth=profile.rollout_truncation_depth,
            reuse_tree=reuse_tree,
            seed=seed,
            label=f"MCTS(n={profile.mcts_iterations})",
        )
    if model_key in TRUNCATED_ROLLOUT_DEPTHS:
        truncation_depth = TRUNCATED_ROLLOUT_DEPTHS[model_key]
        iterations = TRUNCATED_ROLLOUT_ITERATIONS.get(model_key, profile.mcts_iterations)
        return MCTSAgent(
            iterations=iterations,
            time_limit_sec=(
                profile.mcts_time_limit_sec or FAST_SEARCH_TIME_LIMIT_SEC
            ),
            rollout_truncation_depth=truncation_depth,
            adaptive_stopping=model_key == "mcts_trunc_8_fast",
            reuse_tree=reuse_tree,
            seed=seed,
            label=f"MCTS-Trunc(n={iterations},d={truncation_depth})",
        )
    if model_key == "is_puct":
        return InformationSetPUCTAgent(
            iterations=profile.mcts_iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            rollout_truncation_depth=profile.rollout_truncation_depth,
            seed=seed,
            label=f"IS-PUCT(n={profile.mcts_iterations})",
        )
    if model_key == "is_puct_fast":
        iterations = min(profile.mcts_iterations, 50)
        return InformationSetPUCTAgent(
            iterations=iterations,
            time_limit_sec=(
                profile.mcts_time_limit_sec or FAST_SEARCH_TIME_LIMIT_SEC
            ),
            rollout_truncation_depth=8,
            adaptive_stopping=True,
            seed=seed,
            label=f"IS-PUCT-Fast(n={iterations},d=8)",
        )
    if model_key == "odin_is_puct_pruned_fast":
        action_filter = None
        if game.name == "Odin":
            from games.odin.policy import pruned_search_actions

            def action_filter(
                _game: Game, state: Any, player_id: int, legal: list[Any]
            ) -> list[Any]:
                return pruned_search_actions(
                    state,
                    player_id,
                    legal,
                    max_actions=12,
                )

        return InformationSetPUCTAgent(
            iterations=profile.mcts_iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            rollout_truncation_depth=profile.rollout_truncation_depth,
            action_filter=action_filter,
            seed=seed,
            label=f"Odin-IS-PUCT-Pruned-Fast(n={profile.mcts_iterations})",
        )
    if model_key == "is_puct_strong":
        iterations = max(profile.mcts_iterations, 150)
        return InformationSetPUCTAgent(
            iterations=iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            rollout_truncation_depth=-1,
            seed=seed,
            label=f"IS-PUCT-Strong(n={iterations})",
        )
    if model_key in IS_PUCT_GAME_PROFILES:
        pg = IS_PUCT_GAME_PROFILES[model_key].get(
            game.name,
            ISPuctGameProfile(
                iterations=profile.mcts_iterations,
                rollout_truncation_depth=profile.rollout_truncation_depth,
            ),
        )
        kwargs: dict[str, Any] = {}
        if pg.c_puct is not None:
            kwargs["c_puct"] = pg.c_puct
        return InformationSetPUCTAgent(
            iterations=pg.iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            rollout_truncation_depth=pg.rollout_truncation_depth,
            seed=seed,
            label=(f"IS-PUCT-PG(n={pg.iterations},d={pg.rollout_truncation_depth})"),
            **kwargs,
        )
    if model_key == "mcts_pw":
        return MCTSAgent(
            iterations=profile.mcts_iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            rollout_truncation_depth=profile.rollout_truncation_depth,
            progressive_widening=True,
            chance_outcome_mode="exact",
            reuse_tree=reuse_tree,
            seed=seed,
            label=f"MCTS-PW(n={profile.mcts_iterations})",
        )
    raise ValueError(f"unknown search model key: {model_key}")


def json_safe(value: Any) -> Any:
    """Convert diagnostic values to JSON-safe primitives."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: json_safe(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(json_safe(key)): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(item) for item in value]
    return repr(value)


def serializable_search_stats(agent: Agent) -> dict[str, Any]:
    """Return JSON-safe search stats without embedding SearchResult objects."""

    stats: SearchStats | None = agent.last_search_stats()
    if stats is None:
        return {}
    extra = json_safe(dict(stats.extra or {}))
    extra.pop("search_result", None)
    return {
        "iterations": stats.iterations,
        "elapsed_sec": stats.elapsed_sec,
        "root_value": stats.root_value,
        "extra": extra,
    }
