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
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, TypedDict

from agents.base import Agent, SearchStats
from agents.belief_alphabeta_agent import BeliefAlphaBetaAgent
from agents.defaults import TOURNAMENT, VALID_AGENT_KEYS, AgentProfile, AgentRequest
from agents.factory import Option
from agents.is_puct_agent import InformationSetPUCTAgent
from agents.mcts_agent import MCTSAgent
from agents.model_catalog import model_keys
from agents.profiles import play_worlds, seat_worlds
from agents.tree_search_agent import AlphaBetaAgent
from algorithms.constants import FAST_SEARCH_TIME_LIMIT_SEC
from engine.game import Game, GameType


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
    reuse_tree: bool | None = None

    def worlds(self, game_key: Game | str, override: int | None = None) -> int:
        """Named experiments use one outer world unless the caller requests more."""
        if override is None and self.name != TOURNAMENT.name:
            return 1
        return play_worlds(game_key, override)

    def __post_init__(self) -> None:
        if self.reuse_tree is None:
            object.__setattr__(self, "reuse_tree", self.name == TOURNAMENT.name)
        elif type(self.reuse_tree) is not bool:
            raise ValueError("reuse_tree must be a boolean")
        value = self.alphabeta_time_limit_sec
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("alphabeta_time_limit_sec must be positive and finite")


MATRIX_PROFILES: dict[str, SearchBenchmarkProfile] = {
    "tiny": SearchBenchmarkProfile(
        name="tiny",
        reuse_tree=False,
        games=1,
        mcts_iterations=5,
        alphabeta_depth_offset=-1,
        belief_worlds=1,
        rollout_truncation_depth=-1,
    ),
    "default": SearchBenchmarkProfile(
        name="default",
        reuse_tree=False,
        games=1,
        mcts_iterations=50,
        alphabeta_depth_offset=0,
        belief_worlds=2,
        rollout_truncation_depth=-1,
    ),
    "strong": SearchBenchmarkProfile(
        name="strong",
        reuse_tree=False,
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
    reuse_tree=True,
)

SEARCH_PROFILES = {**MATRIX_PROFILES, TOURNAMENT.name: TOURNAMENT_SEARCH_PROFILE}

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
    reuse_tree: bool | None = None,
) -> Agent:
    """Construct one benchmark/profiler agent by canonical model key."""

    if model_key not in search_model_keys():
        known = ", ".join(search_model_keys())
        raise ValueError(f"unknown search model key: {model_key}; known: {known}")

    if reuse_tree is None:
        reuse_tree = profile.reuse_tree
    if profile.name == TOURNAMENT.name:
        # The profiler reports the model people actually play against. An
        # explicit limit or depth is still an experiment on that same model.
        play_options: dict[str, Option] = {}
        if model_key in {"alphabeta", "belief_alphabeta"}:
            if depth is not None or profile.alphabeta_depth_offset:
                play_options["depth"] = (
                    depth if depth is not None else alphabeta_depth_for_profile(game, profile)
                )
            if model_key == "belief_alphabeta":
                play_options["num_worlds"] = profile.belief_worlds
        if model_key.startswith("mcts"):
            play_options["reuse_tree"] = reuse_tree
        if model_key in {"mcts", "is_puct"} and profile.rollout_truncation_depth != -1:
            play_options["rollout_truncation_depth"] = profile.rollout_truncation_depth
        if model_key == "alphabeta" and profile.alphabeta_time_limit_sec is not None:
            play_options["time_limit_sec"] = profile.alphabeta_time_limit_sec
        if model_key.startswith(("mcts", "is_puct")) and profile.mcts_time_limit_sec is not None:
            play_options["time_limit_sec"] = profile.mcts_time_limit_sec
        return AgentRequest(
            model_key,
            "tournament",
            replace(TOURNAMENT, mcts_iterations=profile.mcts_iterations),
            overrides=tuple(play_options.items()),
        )(seed, game=game)

    search_depth = depth if depth is not None else alphabeta_depth_for_profile(game, profile)
    budget = AgentProfile(
        profile.name,
        profile.mcts_iterations,
        profile.worlds(game),
        profile.alphabeta_time_limit_sec,
    )
    options: dict[str, Option] = {}
    label = None
    if model_key == "alphabeta":
        options["depth"] = search_depth
        label = f"AlphaBeta(d={search_depth})"
    elif model_key == "belief_alphabeta":
        options.update(depth=search_depth, num_worlds=profile.belief_worlds)
        label = f"BeliefAlphaBeta(d={search_depth},K={profile.belief_worlds})"
    elif model_key in {"mcts", "is_puct", "is_puct_fast", "mcts_trunc_8_fast"}:
        iterations = profile.mcts_iterations
        if model_key == "is_puct_fast":
            iterations = min(iterations, 50)
        if model_key in {"mcts", "mcts_trunc_8_fast"}:
            options["reuse_tree"] = reuse_tree
        options["iterations"] = iterations
        if model_key in {"mcts", "is_puct"}:
            options.update(
                rollout_truncation_depth=profile.rollout_truncation_depth,
                time_limit_sec=profile.mcts_time_limit_sec,
            )
            label = f"MCTS(n={iterations})" if model_key == "mcts" else f"IS-PUCT(n={iterations})"
        else:
            truncation = 8
            options.update(
                rollout_truncation_depth=truncation,
                time_limit_sec=profile.mcts_time_limit_sec or FAST_SEARCH_TIME_LIMIT_SEC,
            )
            prefix = "IS-PUCT-Fast" if model_key == "is_puct_fast" else "MCTS-Trunc"
            label = f"{prefix}(n={iterations},d={truncation})"
    return AgentRequest(model_key, "benchmark", budget, label, tuple(options.items()))(
        seed, game=game
    )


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


class SearchStatsSource(Protocol):
    def last_search_stats(self) -> SearchStats | None: ...


class StatsPayload(TypedDict, total=False):
    iterations: int
    elapsed_sec: float
    root_value: float | None
    extra: dict[str, Any]


def serializable_search_stats(agent: SearchStatsSource) -> StatsPayload:
    """Return JSON-safe search stats without embedding SearchResult objects."""
    return serialize_search_stats(agent.last_search_stats())


def serialize_search_stats(stats: SearchStats | None) -> StatsPayload:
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


def resolved_agent_settings(
    agent: Agent, game: Game, *, pimc_worlds: int | None = None
) -> dict[str, Any]:
    """Describe actual constructed budgets; outer and internal beliefs differ."""
    from agents.determinization import DeterminizationWrapper
    from agents.heuristic_agent import HeuristicAgent
    from games.kingdomino.game import KingdominoGame

    imperfect = GameType.IMPERFECT_INFORMATION in game.game_type
    outer = (
        agent.num_worlds
        if isinstance(agent, DeterminizationWrapper)
        else (
            seat_worlds(game, agent, pimc_worlds)
            if imperfect and not agent.handles_imperfect_information
            else 0
        )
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
            **({"board_rules": dict(game.board_rules)} if hasattr(game, "board_rules") else {}),
            "board_size": getattr(game, "board_size", None),
            "point_limit": getattr(game, "point_limit", None),
            "middle_kingdom_bonus": True if isinstance(game, KingdominoGame) else None,
            "harmony_bonus": True if isinstance(game, KingdominoGame) else None,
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
        **{
            field: getattr(search, field, None)
            for field in (
                "use_game_rollout_policy",
                "rollout_action_policy_mode",
                "chance_outcome_mode",
                "use_transposition_table",
                "iterative_deepening",
                "risk_lambda",
                "branch_width",
                "max_nodes",
                "table_size",
                "continuation_weight",
                "override_margin",
            )
        },
        "tree_reuse_requested": getattr(inner, "reuse_tree", None),
        "tree_reuse_effective": reuse,
        "heuristic_configuration": heuristic,
        "heuristic_hook_used": isinstance(inner, HeuristicAgent),
    }
