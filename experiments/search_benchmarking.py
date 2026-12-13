"""Shared search-agent benchmark configuration.

The profiling and fair-benchmark CLIs both need to construct the same
families of search agents with small budget profiles. Keeping that
construction here avoids per-CLI drift, especially for experimental
variants such as truncated-rollout MCTS and progressive-widening MCTS.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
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
from engine.game import Game, GameType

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
    alphabeta_time_limit_sec: float | None = None

    def __post_init__(self) -> None:
        value = self.alphabeta_time_limit_sec
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("alphabeta_time_limit_sec must be positive and finite")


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
            time_limit_sec=profile.alphabeta_time_limit_sec,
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
            time_limit_sec=(profile.mcts_time_limit_sec or FAST_SEARCH_TIME_LIMIT_SEC),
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
            time_limit_sec=(profile.mcts_time_limit_sec or FAST_SEARCH_TIME_LIMIT_SEC),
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

    if isinstance(value, float) and not math.isfinite(value):
        return None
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
    return serialize_search_stats(agent.last_search_stats())


def serialize_search_stats(stats: SearchStats | None) -> dict[str, Any]:
    """Serialize an already captured decision without a fake agent wrapper."""
    if stats is None:
        return {}
    extra = dict(stats.extra or {})
    extra.pop("search_result", None)
    extra = json_safe(extra)
    return {
        "iterations": stats.iterations,
        "elapsed_sec": stats.elapsed_sec,
        "root_value": json_safe(stats.root_value),
        "extra": extra,
    }


def stable_case_seeds(
    base_seed: int,
    game_key: str,
    num_players: int,
    case_index: int = 0,
) -> dict[str, Any]:
    """Domain-separated seeds, independent of process and matrix ordering."""
    case_id = f"{game_key}:{num_players}:{case_index}"

    def derive(role: str, seat: int | None = None) -> int:
        payload = json.dumps(["profile-seeds-v1", base_seed, case_id, role, seat])
        return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big")

    return {
        "case_id": case_id,
        "base_seed": base_seed,
        "deal_seed": derive("deal"),
        "chance_seed": derive("chance"),
        "agent_seeds": {seat: derive("agent", seat) for seat in range(num_players)},
        "determinization_seeds": {
            seat: derive("determinization", seat) for seat in range(num_players)
        },
    }


def collect_benchmark_provenance(root: Path | None = None) -> dict[str, Any]:
    """Hash an allowlist of runtime source, including dirty/untracked content.

    No output, dependency, environment or secret directories are traversed.
    Effective weights are recorded separately from the instantiated agents.
    Compute once per invocation, outside measured search.
    """
    root = (root or Path(__file__).resolve().parents[1]).resolve()
    files: dict[str, str] = {}
    for directory in ("agents", "algorithms", "engine", "games", "experiments", "cli", "rl"):
        for path in sorted((root / directory).rglob("*.py")):
            if not path.is_symlink() and "__pycache__" not in path.parts:
                files[path.relative_to(root).as_posix()] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
    for path in [
        root / "pyproject.toml",
        *sorted((root / "engine/config_defaults").glob("*/*/*.json")),
    ]:
        if path.is_file() and not path.is_symlink():
            files[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    commit = None
    dirty = None
    if (root / ".git").exists():
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            dirty = bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"],
                    cwd=root,
                    stderr=subprocess.DEVNULL,
                )
            )
        except (OSError, subprocess.CalledProcessError):
            pass
    return {
        "schema": "benchmark-provenance-v1",
        "python": sys.version,
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "source_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "source_file_count": len(files),
        "git_commit": commit,
        "git_dirty": dirty,
    }


def resolved_agent_settings(agent: Agent, game: Game, *, pimc_worlds: int = 1) -> dict[str, Any]:
    """Describe actual constructed budgets; outer and internal beliefs differ."""
    from agents.determinization import DeterminizationWrapper
    from agents.heuristic_agent import HeuristicAgent

    imperfect = GameType.IMPERFECT_INFORMATION in game.game_type
    outer = (
        agent.num_worlds
        if isinstance(agent, DeterminizationWrapper)
        else (pimc_worlds if imperfect and not agent.handles_imperfect_information else 0)
    )
    inner = agent.inner if isinstance(agent, DeterminizationWrapper) else agent
    search = getattr(inner, "search", inner)
    evaluator = getattr(inner, "_evaluator", getattr(inner, "evaluator", None))
    weights = getattr(evaluator, "_heuristic_weights", None)
    heuristic = {
        "kind": "resolved_weights"
        if weights is not None
        else ("code_default" if evaluator is None else "custom_evaluator"),
        "weights": json_safe(weights),
        "callable": None
        if evaluator is None
        else (
            f"{getattr(evaluator, '__module__', '')}.{getattr(evaluator, '__qualname__', type(evaluator).__name__)}"
        ),
        "source": type(game).__module__,
    }
    heuristic["sha256"] = hashlib.sha256(json.dumps(heuristic, sort_keys=True).encode()).hexdigest()
    time_limit = getattr(search, "time_limit_sec", None)
    reuse = bool(getattr(inner, "reuse_tree", False))
    if isinstance(inner, MCTSAgent):
        reuse = inner._check_tree_reuse_allowed(game)
    elif isinstance(inner, InformationSetPUCTAgent):
        reuse = True
    return {
        "agent_class": f"{type(inner).__module__}.{type(inner).__name__}",
        "search_semantics_version": 2,
        "pimc_version": 2,
        "game_identity": {
            "name": game.name,
            "rules_version": getattr(game, "rules_version", 1),
            "observation_version": getattr(game, "observation_version", 1),
            "action_codec_version": getattr(game, "action_codec_version", 1),
            "rules_variant": getattr(game, "rules_variant", None),
            "num_players": game.num_players,
            "board_size": getattr(game, "_board_size", None),
            "point_limit": getattr(game, "_point_limit", None),
            "middle_kingdom_bonus": True if game.name == "Kingdomino" else None,
            "harmony_bonus": True if game.name == "Kingdomino" else None,
        },
        "num_players": game.num_players,
        "depth": getattr(inner, "depth", None),
        "iterations": getattr(search, "iterations", None),
        "iteration_budget_semantics": (
            "deadline_replaces_iteration_cap"
            if isinstance(inner, MCTSAgent) and time_limit is not None
            else "iteration_and_deadline_caps"
            if isinstance(inner, InformationSetPUCTAgent) and time_limit is not None
            else "iteration_cap"
            if hasattr(search, "iterations")
            else None
        ),
        "search_stats_iterations_semantics": (
            "legacy_cumulative_root_visits_or_configured_fallback"
            if isinstance(inner, InformationSetPUCTAgent)
            else "agent_specific_work_count"
        ),
        "time_limit_sec": time_limit,
        "time_limit_scope": "cooperative_per_inner_search" if time_limit is not None else None,
        "alphabeta_time_limit_applies": isinstance(inner, AlphaBetaAgent),
        "outer_pimc_worlds": outer,
        "internal_belief_worlds": (
            (inner.num_worlds if imperfect else 1)
            if isinstance(inner, BeliefAlphaBetaAgent)
            else None
        ),
        "internal_particle_count": getattr(inner, "particle_count", None),
        "handles_imperfect_information": inner.handles_imperfect_information,
        "action_policy_mode": (
            "guarded"
            if isinstance(inner, InformationSetPUCTAgent)
            else str(getattr(inner, "action_policy_mode", "rules"))
        ),
        "rollout_truncation_depth": getattr(search, "rollout_truncation_depth", None),
        "effective_rollout_truncation_depth": (
            search._effective_rollout_truncation(game)
            if hasattr(search, "_effective_rollout_truncation")
            else None
        ),
        "adaptive_stopping": getattr(search, "adaptive_stopping", None),
        "tree_reuse_requested": getattr(inner, "reuse_tree", None),
        "tree_reuse_effective": reuse,
        "heuristic_configuration": heuristic,
        "heuristic_hook_used": isinstance(inner, HeuristicAgent),
    }
