"""Shared search-agent benchmark configuration.

The profiling and fair-benchmark CLIs both need to construct the same
families of search agents with small budget profiles. Keeping that
construction here avoids per-CLI drift, especially for experimental
variants such as truncated-rollout MCTS and progressive-widening MCTS.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from agents.base import Agent, SearchStats
from agents.belief_alphabeta_agent import BeliefAlphaBetaAgent
from agents.defaults import TOURNAMENT, VALID_AGENT_KEYS
from agents.is_puct_agent import InformationSetPUCTAgent
from agents.mcts_agent import MCTSAgent
from agents.tree_search_agent import AlphaBetaAgent
from algorithms.search_guidance import TunedLeafGuidance
from engine.action_policy import ActionPolicyMode
from engine.game import Game

TRUNCATED_ROLLOUT_DEPTH = 12
TRUNCATED_ROLLOUT_DEPTHS: dict[str, int] = {
    "mcts_trunc_8": 8,
    "mcts_trunc_8_fast": 8,
    "mcts_trunc_8_150": 8,
    "mcts_trunc": TRUNCATED_ROLLOUT_DEPTH,
    "mcts_trunc_16": 16,
    "mcts_trunc_16_strong": 16,
    "mcts_trunc_24": 24,
    "mcts_trunc_30_long": 30,
    "mcts_trunc_8_tuned": 8,
    "mcts_trunc_30_tuned": 30,
}
TRUNCATED_ROLLOUT_ITERATIONS: dict[str, int] = {
    "mcts_trunc_8_150": 150,
    "mcts_trunc_16_strong": 150,
}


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
    """Experimental per-game IS-PUCT knobs for benchmark sweeps."""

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

CORE_SEARCH_MODEL_KEYS = (
    "heuristic",
    "heuristic_tuned",
    "rl",
    "alphabeta",
    "belief_alphabeta",
    "mcts",
    "mcts_full",
    "is_puct",
    "is_puct_fast",
    "is_puct_strong",
)

EXPERIMENTAL_SEARCH_MODEL_KEYS = (
    "mcts_trunc_8",
    "mcts_trunc_8_fast",
    "mcts_trunc_8_150",
    "mcts_trunc",
    "mcts_trunc_16",
    "mcts_trunc_16_strong",
    "mcts_trunc_24",
    "mcts_trunc_30_long",
    "mcts_trunc_8_tuned",
    "mcts_trunc_30_tuned",
    "mcts_pw",
    "is_puct_pg",
    "is_puct_pg_strong",
    "is_puct_tuned_fast",
    "odin_is_puct_pruned_fast",
    "solitaire_alphabeta_pruned",
    "solitaire_mcts_pruned",
)

DIAGNOSTIC_SEARCH_MODEL_KEYS = (
    "rl_tactical_guarded",
    "alphabeta_pimc_diagnostic",
    "mcts_pimc_diagnostic",
)
RULES_SEARCH_MODEL_KEYS = (
    "heuristic_rules",
    "alphabeta_rules",
    "mcts_rules",
)
DEPRECATED_SEARCH_MODEL_KEYS = (
    # Deprecated alias for rl_tactical_guarded retained for old scripts.
    "rl_forced",
)

MATRIX_MODEL_KEYS = (
    CORE_SEARCH_MODEL_KEYS
    + EXPERIMENTAL_SEARCH_MODEL_KEYS
    + DIAGNOSTIC_SEARCH_MODEL_KEYS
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
            raise ValueError(
                f"{key!r} is diagnostic-only; pass --include-diagnostics to use it"
            )
PROFILE_MODEL_KEYS = (
    "heuristic",
    "heuristic_tuned",
    "mcts_full",
    "mcts_trunc_8_fast",
    "mcts_trunc_30_long",
    "is_puct_fast",
    "is_puct_strong",
    "alphabeta",
    "belief_alphabeta",
)

IS_PUCT_GAME_PROFILES: dict[str, dict[str, ISPuctGameProfile]] = {
    "is_puct_pg": {
        "4 in a Row": ISPuctGameProfile(
            iterations=150,
            rollout_truncation_depth=8,
            c_puct=1.0,
        ),
        "Schotten Totten": ISPuctGameProfile(
            iterations=100,
            rollout_truncation_depth=12,
            c_puct=1.0,
        ),
        "Kingdomino": ISPuctGameProfile(iterations=50, rollout_truncation_depth=-1),
        "Odin": ISPuctGameProfile(iterations=50, rollout_truncation_depth=-1),
    },
    "is_puct_pg_strong": {
        "4 in a Row": ISPuctGameProfile(
            iterations=300,
            rollout_truncation_depth=8,
            c_puct=1.0,
        ),
        "Schotten Totten": ISPuctGameProfile(
            iterations=150,
            rollout_truncation_depth=12,
            c_puct=1.0,
        ),
        "Kingdomino": ISPuctGameProfile(iterations=100, rollout_truncation_depth=-1),
        "Odin": ISPuctGameProfile(iterations=100, rollout_truncation_depth=-1),
    },
}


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

    search_depth = depth if depth is not None else alphabeta_depth_for_profile(game, profile)
    if model_key == "heuristic":
        from agents.defaults import make_heuristic

        return make_heuristic(game=game, label="Heuristic")
    if model_key == "heuristic_rules":
        from agents.defaults import make_heuristic

        return make_heuristic(
            game=game,
            label="Heuristic Rules",
            action_policy_mode=ActionPolicyMode.RULES,
        )
    if model_key == "heuristic_tuned":
        from agents.defaults import make_tuned_heuristic

        return make_tuned_heuristic(game=game, label="Tuned Heuristic")
    if model_key == "rl":
        from agents.defaults import make_rl

        return make_rl(
            game=game,
            label="RL",
            checkpoint_dir=str(rl_checkpoint_dir),
        )
    if model_key in {"rl_tactical_guarded", "rl_forced"}:
        from agents.defaults import make_rl

        return make_rl(
            game=game,
            label="RL Tactical Guarded",
            checkpoint_dir=str(rl_checkpoint_dir),
            tactical_guard=True,
        )
    if model_key == "alphabeta":
        return AlphaBetaAgent(
            depth=search_depth,
            use_transposition_table=True,
            label=f"AlphaBeta(d={search_depth})",
        )
    if model_key == "alphabeta_rules":
        return AlphaBetaAgent(
            depth=search_depth,
            use_transposition_table=True,
            action_policy_mode=ActionPolicyMode.RULES,
            label=f"AlphaBeta-Rules(d={search_depth})",
        )
    if model_key == "solitaire_alphabeta_pruned":
        return AlphaBetaAgent(
            depth=search_depth,
            use_transposition_table=True,
            action_policy_mode=ActionPolicyMode.PRUNED,
            label=f"Solitaire-AlphaBeta-Pruned(d={search_depth})",
        )
    if model_key == "alphabeta_pimc_diagnostic":
        return AlphaBetaAgent(
            depth=search_depth,
            use_transposition_table=True,
            label=f"AlphaBeta-PIMC-Diagnostic(d={search_depth})",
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
    if model_key == "mcts_rules":
        return MCTSAgent(
            iterations=profile.mcts_iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            rollout_truncation_depth=profile.rollout_truncation_depth,
            action_policy_mode=ActionPolicyMode.RULES,
            use_game_rollout_policy=False,
            reuse_tree=reuse_tree,
            seed=seed,
            label=f"MCTS-Rules(n={profile.mcts_iterations})",
        )
    if model_key == "solitaire_mcts_pruned":
        return MCTSAgent(
            iterations=profile.mcts_iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            rollout_truncation_depth=profile.rollout_truncation_depth,
            action_policy_mode=ActionPolicyMode.PRUNED,
            rollout_action_policy_mode=ActionPolicyMode.PRUNED,
            reuse_tree=reuse_tree,
            seed=seed,
            label=f"Solitaire-MCTS-Pruned(n={profile.mcts_iterations})",
        )
    if model_key == "mcts_pimc_diagnostic":
        return MCTSAgent(
            iterations=profile.mcts_iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            rollout_truncation_depth=profile.rollout_truncation_depth,
            reuse_tree=reuse_tree,
            seed=seed,
            label=f"MCTS-PIMC-Diagnostic(n={profile.mcts_iterations})",
        )
    if model_key == "mcts_full":
        return MCTSAgent(
            iterations=profile.mcts_iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            rollout_truncation_depth=0,
            reuse_tree=reuse_tree,
            seed=seed,
            label=f"MCTS-Full(n={profile.mcts_iterations})",
        )
    if model_key in TRUNCATED_ROLLOUT_DEPTHS:
        truncation_depth = TRUNCATED_ROLLOUT_DEPTHS[model_key]
        iterations = TRUNCATED_ROLLOUT_ITERATIONS.get(model_key, profile.mcts_iterations)
        value_fn = None
        if model_key.endswith("_tuned"):
            from agents.defaults import make_tuned_leaf_rewards

            value_fn = make_tuned_leaf_rewards(game)
        label_prefix = "MCTS-Trunc-Tuned" if value_fn is not None else "MCTS-Trunc"
        return MCTSAgent(
            iterations=iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            value_fn=value_fn,
            rollout_truncation_depth=truncation_depth,
            reuse_tree=reuse_tree,
            seed=seed,
            label=f"{label_prefix}(n={iterations},d={truncation_depth})",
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
        return InformationSetPUCTAgent(
            iterations=profile.mcts_iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            rollout_truncation_depth=profile.rollout_truncation_depth,
            seed=seed,
            label=f"IS-PUCT-Fast(n={profile.mcts_iterations})",
        )
    if model_key == "is_puct_tuned_fast":
        from agents.defaults import make_tuned_leaf_rewards

        return InformationSetPUCTAgent(
            iterations=profile.mcts_iterations,
            time_limit_sec=profile.mcts_time_limit_sec,
            rollout_truncation_depth=profile.rollout_truncation_depth,
            guidance=TunedLeafGuidance(make_tuned_leaf_rewards(game)),
            seed=seed,
            label=f"IS-PUCT-Tuned-Fast(n={profile.mcts_iterations})",
        )
    if model_key == "odin_is_puct_pruned_fast":
        action_filter = None
        if game.name == "Odin":
            from games.odin.policy import pruned_search_actions

            def action_filter(_game: Game, state: Any, player_id: int, legal: list[Any]) -> list[Any]:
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
            label=(
                f"IS-PUCT-PG(n={pg.iterations},"
                f"d={pg.rollout_truncation_depth})"
            ),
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
        return json_safe(asdict(value))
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
