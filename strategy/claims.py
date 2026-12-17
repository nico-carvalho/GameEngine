"""Independent confirmation tests for initiative and opening treatments."""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from strategy.adapters.registry import get_strategy_adapter
from strategy.contracts import Evidence
from strategy.maps import planned_treatment_family, strategy_maps
from strategy.statistics import (
    INITIATIVE_BOOTSTRAP_SAMPLES,
    PRACTICAL_EFFECT_WIN_SHARE,
    cluster_sign_flip_p,
    stratified_cluster_mean,
)
from strategy.types import (
    ClaimStatus,
    EvidenceKind,
    StrategyClaim,
    require_supported_run,
)


def confirmation_limits(instruments: int, family: int, player_counts: int) -> dict[str, Any]:
    return {
        "opening_family_size": family,
        "opening_alpha": 0.05 / max(1, instruments * family),
        "initiative_alpha": 0.05 / max(1, instruments * player_counts),
    }


def _confirms(
    direction: int,
    discovery: float,
    discovery_count: int,
    holdout: float | None,
    holdout_count: int,
    low: float | None,
    high: float | None,
    p: float | None,
    minimum: int,
    alpha: float,
) -> bool:
    return (
        direction in (-1, 1)
        and direction * discovery > 0
        and min(discovery_count, holdout_count) >= minimum
        and holdout is not None
        and direction * holdout >= PRACTICAL_EFFECT_WIN_SHARE
        and low is not None
        and high is not None
        and (low > 0 if direction > 0 else high < 0)
        and p is not None
        and p <= alpha
    )


@dataclass(frozen=True)
class _Confirmation:
    game_key: str
    required: set[str]
    minimum: int
    frozen: dict[str, int]
    confirmatory: bool
    player_counts: int
    bias_score: float
    planned_treatments: dict[str, list[str]]
    policy: dict[str, Any]


def claims(
    run: dict[str, Any],
    matches: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    maps: dict[str, list[dict[str, Any]]],
    bias: dict[str, Any],
) -> list[StrategyClaim]:
    game_key = run["spec"]["game_key"]
    confirmatory = (
        bool(run.get("confirmation_finalizing"))
        and run.get("spec", {}).get("metadata", {}).get("sampling_plan") != "parallel_shard"
    )
    if confirmatory:
        try:
            require_supported_run(run)
        except ValueError:
            confirmatory = False
    spec = run["spec"]
    policy = run.get("provenance", {}).get("evidence_policy", {})
    required = {
        f"{model}@{profile}"
        for model in spec["model_keys"]
        if model != "random"
        for profile in (spec["profile"], *spec.get("comparison_profiles", []))
        if profile not in policy.get("profile_aliases", {})
    }
    minimum = spec.get("stopping_min_games", 30)
    metadata = spec.get("metadata", {})
    frozen = metadata.get("directions", {})
    confirmatory = (
        confirmatory
        and run.get("provenance", {}).get("parallel_merge", {}).get("planned", True)
        and policy.get("distinct_budgets", True)
        and metadata.get("sampling_plan") != "exploratory"
    )
    player_counts = len(spec.get("player_counts", [2]))
    context = _Confirmation(
        game_key,
        required,
        minimum,
        frozen,
        confirmatory and spec.get("target_ci_half_width") is None,
        player_counts,
        bias["score"],
        run.get("provenance", {}).get("planned_treatments", {}),
        policy,
    )
    return _initiative_claims(context, matches) + _opening_claims(context, matches, decisions)


def _initiative_claims(
    context: _Confirmation, matches: list[dict[str, Any]]
) -> list[StrategyClaim]:
    claims: list[StrategyClaim] = []
    game_key = context.game_key
    required = context.required
    minimum = context.minimum
    frozen = context.frozen
    confirmatory = context.confirmatory
    player_counts = context.player_counts
    initiative_alpha = confirmation_limits(len(required), 0, player_counts)["initiative_alpha"]
    observational = [row for row in matches if not row["intervention"] and row["clean"]]
    for players in sorted({row["player_count"] for row in observational}):
        model_blocks: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        holdout_effects: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row in observational:
            if row["player_count"] != players:
                continue
            model = row["instruments"].get(0, "unknown")
            others = [row["rewards"].get(seat, 0.0) for seat in range(1, players)]
            effect = row["rewards"].get(0, 0.0) - statistics.fmean(others)
            if row["holdout"]:
                holdout_effects[model][str(row["seed"])].append(effect)
            else:
                model_blocks[model][str(row["seed"])].append(effect)
        if not model_blocks:
            continue
        model_effects = {
            model: statistics.fmean(statistics.fmean(values) for values in blocks.values())
            for model, blocks in model_blocks.items()
        }
        strong = {
            model: effect
            for model, effect in model_effects.items()
            if not model.startswith("random@")
        }
        primary = strong or model_effects
        effect, low, high = stratified_cluster_mean(
            {m: dict(model_blocks[m]) for m in strong} or dict(model_blocks),
            samples=INITIATIVE_BOOTSTRAP_SAMPLES,
        )
        assert effect is not None  # model_blocks is nonempty and every block has outcomes.
        directions = {effect_value > 0 for effect_value in strong.values() if effect_value != 0}
        direction = 1 if effect > 0 else -1
        holdout_direction = bool(required) and required <= strong.keys() and not frozen
        for model in sorted(required):
            if not holdout_direction or model not in holdout_effects:
                holdout_direction = False
                break
            evidence = {model: dict(holdout_effects[model])}
            interval = stratified_cluster_mean(evidence)
            holdout_direction = _confirms(
                direction,
                strong[model],
                len(model_blocks[model]),
                interval[0],
                len(holdout_effects[model]),
                interval[1],
                interval[2],
                cluster_sign_flip_p(evidence),
                minimum,
                initiative_alpha,
            )
        practical = PRACTICAL_EFFECT_WIN_SHARE
        families = {instrument.split("@", 1)[0] for instrument in strong}
        profiles = {instrument.split("@", 1)[1] for instrument in strong}
        robust = (
            confirmatory
            and len(families) >= 2
            and len(profiles) >= 2
            and len(directions) <= 1
            and holdout_direction
            and (low is not None and high is not None and (low > 0 or high < 0))
            and abs(effect) >= practical
        )
        status = (
            ClaimStatus.ROBUST
            if robust
            else (ClaimStatus.MODEL_SENSITIVE if len(directions) > 1 else ClaimStatus.EXPLORATORY)
        )
        conclusive = low is not None and high is not None and (low > 0 or high < 0)
        label = (
            "No detectable initial-seat advantage"
            if not conclusive
            else "The initial seat has an advantage under tested policies"
            if effect > 0
            else "Later seats have an advantage under tested policies"
        )
        claims.append(
            StrategyClaim(
                "initiative",
                game_key,
                players,
                label,
                status,
                EvidenceKind.PAIRED_OBSERVED,
                effect,
                low,
                high,
                len({seed for name in primary for seed in model_blocks[name]}),
                primary,
                context.bias_score,
                (
                    "Paired observational seat contrast; seats were not experimentally assigned.",
                    "Model-relative continuation policies; not a solved-game proof.",
                ),
                {
                    "frozen_claim": {
                        "direction": direction,
                        "alpha": initiative_alpha,
                        "required_instruments": sorted(required),
                        "minimum_blocks": minimum,
                        "practical_effect": practical,
                        "confirmation_test": "paired sign flip; Bonferroni over required strata/player counts",
                    },
                    "leave_one_model_out": {
                        excluded: statistics.fmean(
                            value for model, value in primary.items() if model != excluded
                        )
                        for excluded in primary
                        if len(primary) > 1
                    },
                    "model_effect_range": (
                        max(primary.values()) - min(primary.values()) if primary else 0.0
                    ),
                    "model_effect_sd": (
                        statistics.stdev(primary.values()) if len(primary) > 1 else 0.0
                    ),
                },
            )
        )

    return claims


def _opening_claims(
    context: _Confirmation, matches: list[dict[str, Any]], decisions: list[dict[str, Any]]
) -> list[StrategyClaim]:
    claims: list[StrategyClaim] = []
    game_key = context.game_key
    required = context.required
    minimum = context.minimum
    frozen = context.frozen
    confirmatory = context.confirmatory
    player_counts = context.player_counts
    policy = context.policy
    # Retain random controls in descriptive maps, outside the primary contrast.
    matches = [
        r
        for r in matches
        if r["intervention"]
        and r.get("treatment_player") is not None
        and (not required or r["instruments"][r["treatment_player"]] in required)
    ]
    discovery_maps = strategy_maps(
        [row for row in matches if not row["holdout"]],
        [],
        effect_unit="win_share",
        planned_treatments=context.planned_treatments,
    )
    confirmation_maps = strategy_maps(
        [row for row in matches if row["holdout"]],
        [],
        effect_unit="win_share",
        planned_treatments=context.planned_treatments,
    )
    confirmation_family_size = max(
        len(discovery_maps["causal_standardized"]),
        len(planned_treatment_family(context.planned_treatments)),
    )
    limits = confirmation_limits(len(required), confirmation_family_size, player_counts)
    if any(key in policy and policy[key] != value for key, value in limits.items()):
        raise ValueError("confirmation thresholds differ from the frozen plan")
    if required:
        if any("opening_labels" not in row for row in decisions):
            assign_opening_roles(decisions, game_key)
        decisions = [r for r in decisions if r["instruments"][r["player_id"]] in required]
    opening_observed = opening_observed_effects(decisions, game_key=game_key)
    opening_holdout = opening_observed_effects(decisions, holdout_only=True, game_key=game_key)
    for row in discovery_maps["causal_standardized"]:
        effects = row.get("models", {})
        strong = {
            model: value for model, value in effects.items() if not model.startswith("random@")
        }
        directions = {value > 0 for value in strong.values() if value != 0}
        families = {instrument.split("@", 1)[0] for instrument in strong}
        profiles = {instrument.split("@", 1)[1] for instrument in strong}
        key = (row["player_count"], row["map_bin"])
        observed = opening_observed.get(key)
        observed_holdout = opening_holdout.get(key)
        causal_holdout = {
            item["model"]: item["effect"]
            for item in confirmation_maps["causal"]
            if (item["player_count"], item["map_bin"]) == key
        }
        strong_holdout = {
            model: value
            for model, value in causal_holdout.items()
            if not model.startswith("random@")
        }
        observed_agrees = observed is not None and observed["effect"] * row["effect"] > 0
        direction = (
            frozen.get(f"{key[0]}:{key[1]}", 0) if frozen else (1 if row["effect"] > 0 else -1)
        )
        alpha = limits["opening_alpha"]
        confirmations = {
            item["model"]: item
            for item in confirmation_maps["causal"]
            if (item["player_count"], item["map_bin"]) == key
        }
        discovery = {
            item["model"]: item
            for item in discovery_maps["causal"]
            if (item["player_count"], item["map_bin"]) == key
        }
        confirmed = (
            bool(required)
            and required <= confirmations.keys()
            and required <= discovery.keys()
            and all(
                _confirms(
                    direction,
                    discovery[model]["effect"],
                    discovery[model]["sample_size"],
                    confirmations[model]["effect"],
                    confirmations[model]["sample_size"],
                    confirmations[model]["ci_low"],
                    confirmations[model]["ci_high"],
                    confirmations[model].get("p_value"),
                    minimum,
                    alpha,
                )
                for model in required
            )
        )
        holdout_agrees = (
            confirmed
            and observed_holdout is not None
            and observed_holdout["effect"] * row["effect"] > 0
            and bool(strong_holdout)
            and all(value * row["effect"] > 0 for value in strong_holdout.values())
        )
        robust = (
            confirmatory
            and len(families) >= 2
            and len(profiles) >= 2
            and len(directions) <= 1
            and observed_agrees
            and holdout_agrees
            and row["ci_low"] is not None
            and row["ci_high"] is not None
            and (row["ci_low"] > 0 or row["ci_high"] < 0)
            and bool(row.get("significant_fdr"))
            and abs(row["effect"]) >= PRACTICAL_EFFECT_WIN_SHARE
        )
        model_sensitive = len(directions) > 1
        evidence_conflict = observed is not None and not observed_agrees
        claims.append(
            StrategyClaim(
                "opening",
                game_key,
                row["player_count"],
                (
                    f"{plain_treatment_label(game_key, row['map_bin'], row['player_count'])} "
                    f"has {'higher' if row['effect'] > 0 else 'lower'} win share after "
                    "the forced opening"
                ),
                (
                    ClaimStatus.ROBUST
                    if robust
                    else ClaimStatus.MODEL_SENSITIVE
                    if model_sensitive
                    else ClaimStatus.EVIDENCE_CONFLICT
                    if evidence_conflict
                    else ClaimStatus.EXPLORATORY
                ),
                EvidenceKind.CAUSAL_MODEL_RELATIVE,
                row["effect"],
                row["ci_low"],
                row["ci_high"],
                row.get("sample_size", 0),
                strong,
                context.bias_score,
                ("Treatment uses a representative action for this canonical opening bin.",),
                {
                    "treatment": row["map_bin"],
                    "frozen_claim": {
                        "direction": direction,
                        "alpha": alpha,
                        "player_count": key[0],
                        "effect_unit": "win_share",
                        "required_instruments": sorted(required),
                        "minimum_blocks": minimum,
                        "practical_effect": PRACTICAL_EFFECT_WIN_SHARE,
                        "family_size": confirmation_family_size,
                        "confirmation_test": "paired sign flip; Bonferroni over discovery treatment family and required strata",
                    },
                    "observed_opening_effect": observed["effect"] if observed else None,
                    "observed_causal_agreement": observed_agrees,
                    "holdout_observed_effect": (
                        observed_holdout["effect"] if observed_holdout else None
                    ),
                    "holdout_causal_model_effects": strong_holdout,
                    "model_effect_range": row.get("heterogeneity_range", 0.0),
                    "model_effect_sd": row.get("heterogeneity_sd", 0.0),
                    "leave_one_model_out": {
                        excluded: statistics.fmean(
                            value for model, value in strong.items() if model != excluded
                        )
                        for excluded in strong
                        if len(strong) > 1
                    },
                },
            )
        )
    return claims


def plain_treatment_label(game_key: str, treatment: str, player_count: int) -> str:
    return get_strategy_adapter(game_key).plain_label(treatment, player_count)


def assign_opening_roles(decisions: list[dict[str, Any]], game_key: str) -> None:
    adapter = get_strategy_adapter(game_key)

    matches: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in decisions:
        row["opening_labels"] = []
        if not row["intervention"]:
            matches[row["match_id"]].append(row)
    for rows in matches.values():
        ordered = sorted(rows, key=lambda r: r["turn"])
        first = ordered[0]
        first["opening_labels"] = adapter.opening_labels(
            first["map_bin"], first["action_family"], first["features"]
        )
        first["opening_role"] = "opener"
        if len(ordered) > 1:
            reply = ordered[1]
            reply["opening_role"] = "reply:" + first["map_bin"]
            reply["opening_labels"] = [adapter.reply_label(first, reply)]


def opening_observed_effects(
    decisions: list[dict[str, Any]], *, holdout_only: bool = False, game_key: str = "four_in_a_row"
) -> dict[tuple[int, str], dict[str, Any]]:
    if any("opening_labels" not in row for row in decisions):
        assign_opening_roles(decisions, game_key)
    cells: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in decisions:
        if not row["opening_labels"] or bool(row["holdout"]) != holdout_only:
            continue
        actor = row["player_id"]
        lineup = tuple(row["instruments"][seat] for seat in range(row["player_count"]))
        cells[row["player_count"], actor, lineup, row["opening_role"]].append(row)
    contrasts: dict[tuple[int, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for (players, actor, lineup, _), rows in cells.items():
        labels = {label for row in rows for label in row["opening_labels"]}
        for label in labels:
            blocks: dict[str, list[tuple[float, bool]]] = defaultdict(list)
            for row in rows:
                blocks[str(row["seed"])].append(
                    (row["rewards"][actor], label in row["opening_labels"])
                )
            if all(label in row["opening_labels"] for row in rows):
                continue
            selected = [
                statistics.fmean(v for v, chosen in pairs if chosen)
                for pairs in blocks.values()
                if any(chosen for _, chosen in pairs)
            ]
            baseline = [statistics.fmean(v for v, _ in pairs) for pairs in blocks.values()]
            contrasts[players, label][lineup[actor]].append(
                statistics.fmean(selected) - statistics.fmean(baseline)
            )
    result = {}
    for key, by_model in contrasts.items():
        means = {model: statistics.fmean(values) for model, values in by_model.items()}
        result[key] = {"effect": statistics.fmean(means.values()), "models": means}
    return result


def claim_from_payload(item: Evidence) -> StrategyClaim:
    return StrategyClaim(
        question_key=item["question_key"],
        game_key=item["game_key"],
        player_count=item["player_count"],
        label=item["label"],
        status=ClaimStatus(item["status"]),
        evidence_kind=EvidenceKind(item["evidence_kind"]),
        effect=item["effect"],
        ci_low=item["ci_low"],
        ci_high=item["ci_high"],
        sample_size=item["sample_size"],
        model_effects=item["model_effects"],
        bias_score=item["bias_score"],
        limitations=tuple(item.get("limitations", ())),
        sensitivity=dict(item.get("sensitivity", {})),
    )
