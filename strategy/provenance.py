"""Freeze source identity, resolved weights, budgets and evidence policy."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agents.defaults import (
    ALL_PROFILES,
    AgentRequest,
    load_best_heuristic_weights,
    load_tuned_heuristic_weights,
)
from algorithms.constants import ADAPTIVE_CHECK_INTERVAL, first_adaptive_check
from experiments.search_benchmarking import resolved_agent_settings
from games.registry import make_game
from strategy.adapters.registry import get_strategy_adapter
from strategy.claims import confirmation_limits
from strategy.maps import planned_treatment_family
from strategy.planning import CampaignPlan
from strategy.statistics import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_CONFIDENCE,
    INITIATIVE_BOOTSTRAP_SAMPLES,
    PRACTICAL_EFFECT_WIN_SHARE,
    SIGN_FLIP_SAMPLES,
    STATISTICS_SEED,
)
from strategy.store import SCHEMA_VERSION
from strategy.types import StrategyExperimentSpec, artifact_versions

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolved_weights(spec: StrategyExperimentSpec) -> dict[str, Any]:
    game = make_game(spec.game_key, num_players=spec.player_counts[0], seed=spec.seed)
    return {
        "promoted": load_best_heuristic_weights(game),
        "tuned": load_tuned_heuristic_weights(game),
    }


def provenance(spec: StrategyExperimentSpec) -> dict[str, Any]:
    try:
        revision_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
        revision = revision_result.stdout.strip() or "unknown"
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        revision = "unknown"
        status = "unknown"
    adapter = get_strategy_adapter(spec.game_key)
    profiles = (spec.profile, *spec.comparison_profiles)
    planner = CampaignPlan(spec)
    schedule = planner.seed_plan()
    planned_treatments: dict[str, list[str]] = {}
    for players in spec.player_counts:
        for seed, _held_out, intervene in schedule:
            if intervene:
                for treatment, group, _actions in planner.opening_arms(players, seed):
                    planned_treatments.setdefault(
                        f"p{players}:seed{seed}:group:{group}", []
                    ).append(treatment)

    family = planned_treatment_family(planned_treatments)
    models = set(spec.model_keys) - {"random"}

    # Resolve the real factories. IS-PUCT caps can make different requested
    # profiles identical, while plain heuristics have no search budget.
    game = make_game(spec.game_key, num_players=spec.player_counts[0], seed=spec.seed)
    budgets = {}
    canonical: dict[str, str] = {}
    aliases: dict[str, str] = {}
    for name in profiles:
        if name not in ALL_PROFILES:
            raise ValueError(f"unknown strategy budget profile: {name}")
        resolved = {}
        effective = {}
        for model in sorted(models):
            agent = AgentRequest(model, "atlas", ALL_PROFILES[name])(spec.seed, game=game)
            settings = resolved_agent_settings(agent, game, pimc_worlds=spec.determinization_worlds)
            budget = {
                key: settings[key]
                for key in (
                    "iterations",
                    "iteration_budget_semantics",
                    "depth",
                    "time_limit_sec",
                    "time_limit_scope",
                    "adaptive_stopping",
                    "effective_rollout_truncation_depth",
                    "outer_pimc_worlds",
                    "internal_belief_worlds",
                    "internal_particle_count",
                    "tree_reuse_effective",
                    "iterative_deepening",
                    "use_game_rollout_policy",
                    "action_policy_mode",
                )
                if settings[key] is not None
            }
            if budget.get("adaptive_stopping"):
                budget["first_adaptive_check"] = first_adaptive_check(budget["iterations"])
                budget["adaptive_check_interval"] = ADAPTIVE_CHECK_INTERVAL
            resolved[model] = budget
            # A timed MCTS uses the nominal count only for adaptive checks.
            effective[model] = budget.copy()
            if budget.get("iteration_budget_semantics") == "deadline_replaces_iteration_cap":
                del effective[model]["iterations"]
        budgets[name] = resolved
        # Compare whole lineups. A fixed heuristic can face a different opponent.
        original = canonical.setdefault(json.dumps(effective, sort_keys=True), name)
        if original != name:
            aliases[name] = original
    distinct = len(canonical) >= 2
    limits = confirmation_limits(len(models) * len(canonical), len(family), len(spec.player_counts))
    alpha = limits["opening_alpha"]
    if spec.metadata.get("sampling_plan") == "confirmatory":
        directions = spec.metadata.get("directions", {})
        if (
            not distinct
            or len(models) < 2
            or spec.target_ci_half_width is not None
            or not directions
            or not spec.metadata.get("comparison_groups")
            or not family
            or alpha < 4 / (SIGN_FLIP_SAMPLES + 1)
        ):
            raise ValueError("infeasible confirmation family, directions or budget profiles")
        held = {seed for seed, h, _ in schedule if h}
        for target, sign in directions.items():
            if sign not in (-1, 1):
                raise ValueError("invalid confirmation direction")
            players, treatment = target.split(":", 1)
            seeds = {
                int(k.split(":")[1][4:])
                for k, arms in planned_treatments.items()
                if k.startswith(f"p{players}:") and treatment in arms
            }
            if (
                min(len(seeds & held), len(seeds - held)) < spec.stopping_min_games
                or 2.0 ** (1 - len(seeds & held)) > alpha
            ):
                raise ValueError(f"infeasible confirmation support for {target}")
    weights = _resolved_weights(spec)
    provenance: dict[str, Any] = {
        "git_revision": revision,
        "git_dirty": bool(status.strip()),
        "source_fingerprint": source_fingerprint(spec.game_key),
        "artifact_versions": artifact_versions(spec.game_key),
        "weights_fingerprint": hashlib.sha256(
            json.dumps(weights, sort_keys=True).encode()
        ).hexdigest(),
        "resolved_weights": weights,
        "evidence_policy": {
            "distinct_budgets": distinct,
            "effective_budgets": budgets,
            "profile_aliases": aliases,
            **limits,
            "confidence": DEFAULT_CONFIDENCE,
            "bootstrap_samples": DEFAULT_BOOTSTRAP_SAMPLES,
            "initiative_bootstrap_samples": INITIATIVE_BOOTSTRAP_SAMPLES,
            "sign_flip_samples": SIGN_FLIP_SAMPLES,
            "resampling_seed": STATISTICS_SEED,
            "correlation_seed": "42 + player_count",
            "confirmation_multiplicity": "Bonferroni across frozen treatment/stratum family; initiative across strata/player counts",
            "practical_effect_win_share": PRACTICAL_EFFECT_WIN_SHARE,
            "minimum_blocks_per_stratum": spec.stopping_min_games,
            "weighting": "equal_instrument; equal_seed_blocks",
            "confirmation": "fixed held-out seed budget; discovery-defined directions and treatments",
            "required_instruments": [
                f"{model}@{profile}"
                for model in spec.model_keys
                if model != "random"
                for profile in canonical.values()
            ],
        },
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "strategy_schema": SCHEMA_VERSION,
        "adapter": type(adapter).__name__,
        "feature_visibility": {
            name: visibility.value for name, visibility in adapter.feature_visibility().items()
        },
        "questions": [asdict(question) for question in adapter.questions()],
        "outcome_definition": {
            "primary": "win_share",
            "values": {"unique_win": 1.0, "unresolved_draw": 0.5, "loss": 0.0},
            "score_proxies_are_secondary_only": True,
        },
        "budget_profiles": {
            name: asdict(ALL_PROFILES[name]) for name in profiles if name in ALL_PROFILES
        },
        "planned_treatments": planned_treatments,
        "seed_schedule": {
            "blocks": [
                {"seed": seed, "holdout": held_out, "intervention": intervene}
                for seed, held_out, intervene in schedule
            ],
            "first": spec.seed,
            "count_per_configuration": spec.games_per_configuration,
            "chance_and_determinization_paired": True,
        },
    }

    for key, expected in spec.metadata.get("confirmation_source", {}).items():
        if provenance.get(key) != expected:
            raise ValueError(f"incompatible confirmation source: {key}")
    return provenance


def source_fingerprint(game_key: str) -> str:
    digest = hashlib.sha256()
    roots = [
        PROJECT_ROOT / "strategy",
        PROJECT_ROOT / "engine",
        PROJECT_ROOT / "agents",
        PROJECT_ROOT / "algorithms",
        PROJECT_ROOT / "games" / "registry.py",
        PROJECT_ROOT / "games" / game_key,
        PROJECT_ROOT / "experiments" / "match_runner.py",
        PROJECT_ROOT / "experiments" / "search_benchmarking.py",
    ]
    for root in roots:
        if not root.exists():
            continue
        paths = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for path in paths:
            relative = path.relative_to(PROJECT_ROOT).as_posix()
            digest.update(relative.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()
