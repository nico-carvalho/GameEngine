"""Orchestrate campaign analysis, exploratory filters and frozen aggregates."""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from typing import Any

from strategy.claims import (
    assign_opening_roles,
    claim_from_payload,
    opening_observed_effects,
    plain_treatment_label,
)
from strategy.claims import claims as build_claims
from strategy.contracts import AnalysisResult
from strategy.maps import (
    invalid_intervention_pairs,
    mark_fdr,
    observed_maps,
    strategy_maps,
)
from strategy.outcomes import initiative as build_initiative
from strategy.outcomes import outcome_schema as build_outcome_schema
from strategy.outcomes import outcome_summary
from strategy.outcomes import summary as build_summary
from strategy.queries import load_decisions, load_matches, validate_collection
from strategy.statistics import (
    stratified_cluster_contrast,
    stratified_cluster_correlation,
    total_variation,
)
from strategy.store import StrategyStore
from strategy.types import (
    ClaimStatus,
    EvidenceKind,
    StrategyClaim,
    require_supported_run,
)

# Preserve historical analysis imports during the module transition.
_load_matches = load_matches
_load_decisions = load_decisions
_validate_collection = validate_collection
_observed_maps = observed_maps
_mark_fdr = mark_fdr
_invalid_intervention_pairs = invalid_intervention_pairs
_strategy_maps = strategy_maps
_claims = build_claims
_opening_observed_effects = opening_observed_effects


def analyze_store(
    store: StrategyStore,
    *,
    model: str | None = None,
    profile: str | None = None,
    phase: str | None = None,
    player_count: int | None = None,
    _finalizing: bool = False,
) -> AnalysisResult:
    run = store.run_payload()
    require_supported_run(run)
    scoped = (
        model not in (None, "pooled")
        or profile not in (None, "all")
        or phase not in (None, "all")
        or player_count is not None
    )
    if _finalizing:
        run = dict(run, confirmation_finalizing=True)
    matches = load_matches(store)
    decisions = load_decisions(store)
    assign_opening_roles(decisions, run["spec"]["game_key"])

    def selected(instrument: str) -> bool:
        name, _, budget = instrument.partition("@")
        return (model in (None, "pooled") or name == model) and (
            profile in (None, "all") or budget == profile
        )

    if player_count is not None:
        matches = [row for row in matches if row["player_count"] == player_count]
        decisions = [row for row in decisions if row["player_count"] == player_count]
    if model not in (None, "pooled") or profile not in (None, "all") or phase not in (None, "all"):
        decisions = [
            row
            for row in decisions
            if selected(row["instruments"][row["player_id"]])
            and (phase in (None, "all") or row["phase"] == phase)
        ]
        match_ids = {row["match_id"] for row in decisions}
        matches = [
            row
            for row in matches
            if row["match_id"] in match_ids
            and (
                not row["intervention"]
                or selected(row["instruments"].get(row["treatment_player"], ""))
            )
        ]
    # Keep the complete collection count and individual profile filters. Only
    # one representative of an equivalent lineup contributes to pooled analysis.
    summary = build_summary(matches)
    aliases = run["provenance"].get("evidence_policy", {}).get("profile_aliases", {})
    if aliases and profile in (None, "all"):
        matches = [row for row in matches if row["profile"] not in aliases]
        decisions = [row for row in decisions if row["profile"] not in aliases]
        summary["excluded_alias_matches"] = summary["matches"] - len(matches)
        summary["effective_profiles"] = sorted({row["profile"] for row in matches})
    outcome_schema = build_outcome_schema(run)
    initiative = [row for row in build_initiative(matches, decisions) if selected(row["model"])]
    maps = strategy_maps(
        matches,
        decisions,
        effect_unit=outcome_schema["primary"].get("effect_unit", "legacy reward units"),
        planned_treatments=run["provenance"].get("planned_treatments", {}),
    )
    strategy_families = _strategy_family_evidence(decisions)
    bias = _model_bias(decisions)
    stored_claims = store.rows("SELECT claim_json FROM claims WHERE run_id=?", (run["run_id"],))
    if run["status"] == "complete" and not scoped and not _finalizing:
        claims = [claim_from_payload(json.loads(row["claim_json"])) for row in stored_claims]
    else:
        claims = build_claims(
            dict(run, confirmation_finalizing=_finalizing and not scoped),
            [
                row
                for row in matches
                if selected(
                    row["instruments"].get(
                        row["treatment_player"] if row["intervention"] else 0, ""
                    )
                )
            ],
            decisions,
            maps,
            bias,
        )
    if model not in (None, "pooled"):
        summary["models"] = [model] if matches else []
    return {
        "run": {k: v for k, v in run.items() if k != "confirmation_finalizing"},
        "analysis_scope": "exploratory_filter" if scoped else "campaign",
        "summary": dict(
            summary,
            excluded_unclean_matches=sum(not row["clean"] for row in matches),
            excluded_intervention_pairs=len(
                invalid_intervention_pairs(matches, run["provenance"].get("planned_treatments", {}))
            ),
        ),
        "outcome_schema": outcome_schema,
        "outcomes": [row for row in outcome_summary(matches) if selected(row["model"])],
        "executive_summary": _executive_summary(run, summary, outcome_schema, claims, maps, bias),
        "representative_matches": _representative_matches(matches),
        "feature_schema": _feature_schema(decisions, run["provenance"]),
        "initiative": initiative,
        "maps": maps,
        "strategy_families": strategy_families,
        "bias": bias,
        "claims": [claim.to_dict() for claim in claims],
        "recommendations": [
            claim.to_dict()
            for claim in sorted(
                (claim for claim in claims if claim.status == ClaimStatus.ROBUST),
                key=lambda claim: abs(claim.effect),
                reverse=True,
            )[:3]
        ],
    }


def _executive_summary(
    run: dict[str, Any],
    summary: dict[str, Any],
    outcome_schema: dict[str, Any],
    claims: list[StrategyClaim],
    maps: dict[str, list[dict[str, Any]]],
    bias: dict[str, Any],
) -> dict[str, Any]:
    models = summary["models"]
    profiles = summary.get("effective_profiles", summary["profiles"])
    limitations = []
    if len(models) < 2:
        limitations.append(
            "Only one policy family was tested, so model bias and cross-policy stability "
            "cannot be measured."
        )
    if len(profiles) < 2:
        limitations.append("Only one search budget/profile was tested.")
    if outcome_schema.get("legacy"):
        limitations.append(
            "This is a legacy reward artifact; effect sizes are not win-probability changes."
        )
    if run.get("provenance", {}).get("git_dirty"):
        limitations.append("The campaign was generated from a dirty working tree.")
    opening_sizes = [claim.sample_size for claim in claims if claim.question_key == "opening"]
    if opening_sizes and min(opening_sizes) < 30:
        limitations.append(
            "At least one forced-opening comparison has fewer than 30 paired seed/deal "
            "blocks; bootstrap intervals can be unstable or have zero width."
        )

    initiative = []
    openings = []
    for claim in claims:
        row = {
            "player_count": claim.player_count,
            "statement": claim.label,
            "estimate": claim.effect,
            "ci_low": claim.ci_low,
            "ci_high": claim.ci_high,
            "status": claim.status.value,
            "evidence_kind": claim.evidence_kind.value,
            "sample_size": claim.sample_size,
        }
        if claim.question_key == "initiative":
            initiative.append(row)
        elif claim.question_key == "opening":
            treatment = str(claim.sensitivity.get("treatment", ""))
            causal = next(
                (
                    item
                    for item in maps["causal_standardized"]
                    if item["player_count"] == claim.player_count and item["map_bin"] == treatment
                ),
                {},
            )
            row.update(
                {
                    "treatment": treatment,
                    "treatment_label": plain_treatment_label(
                        run["spec"]["game_key"], treatment, claim.player_count
                    ),
                    "treatment_avg_win_share": causal.get("treatment_avg_win_share"),
                    "control_avg_win_share": causal.get("control_avg_win_share"),
                    "effect_unit": causal.get(
                        "effect_unit",
                        outcome_schema["primary"].get("effect_unit", "reward units"),
                    ),
                }
            )
            openings.append(row)

    return {
        "title": f"{run['spec']['game_key']} strategy campaign",
        "scope": (
            f"{summary['matches']} matches: {summary['observational_matches']} observational "
            f"and {summary['intervention_matches']} forced-opening continuations; "
            f"{len(models)} model {'family' if len(models) == 1 else 'families'} and "
            f"{len(profiles)} budget {'profile' if len(profiles) == 1 else 'profiles'}."
        ),
        "primary_outcome": outcome_schema["primary"],
        "readiness": (
            "confirmatory"
            if any(claim.status == ClaimStatus.ROBUST for claim in claims)
            else "exploratory"
        ),
        "initiative_findings": initiative,
        "opening_findings": sorted(openings, key=lambda item: abs(item["estimate"]), reverse=True),
        "model_bias": {
            "available": bias["available"],
            "score": bias["score"],
            "reason": bias["reason"],
        },
        "limitations": limitations,
        "next_action": (
            "Replicate on held-out seeds with at least two non-random policy families "
            "and report win share, raw score, and score margin separately."
        ),
    }


def _representative_matches(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    strata: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in matches:
        key = (
            bool(row["intervention"]),
            row["treatment"] or "observational",
            row["player_count"],
            row["profile"],
            tuple(sorted(row["models"].items())),
        )
        strata[key].append(row)
    for rows in strata.values():
        rows.sort(key=lambda row: (row["seed"], row["match_id"]))
    selected: list[dict[str, Any]] = []
    depth = 0
    ordered_keys = sorted(strata, key=repr)
    while len(selected) < 100:
        added = False
        for key in ordered_keys:
            if depth < len(strata[key]):
                selected.append(strata[key][depth])
                added = True
                if len(selected) == 100:
                    break
        if not added:
            break
        depth += 1
    return [
        {
            "match_id": row["match_id"],
            "player_count": row["player_count"],
            "seed": row["seed"],
            "models": row["models"],
            "winner": row["winner"],
            "turns": row["turns"],
            "intervention": bool(row["intervention"]),
            "treatment": row["treatment"],
            "role": (f"causal:{row['treatment']}" if row["intervention"] else "observational"),
            "clean": bool(row["clean"]),
        }
        for row in selected
    ]


def persist_analysis(store: StrategyStore, *, finalize: bool = False) -> dict[str, Any]:
    run = store.run_payload()
    require_supported_run(run)
    if run["status"] in {"complete", "publishing"}:
        # Archived derived claims are immutable; reads must never replace them.
        return dict(analyze_store(store))
    if finalize:
        validate_collection(store)
    payload = analyze_store(store, _finalizing=finalize)
    run_id = run["run_id"]
    claims = [claim_from_payload(item) for item in payload["claims"]]
    payload["finalization"] = {
        "complete": finalize,
        "claim_policy": "discovery_only; fixed confirmation; immutable results",
    }
    document = dict(payload)
    store.replace_analysis(run_id, document, claims)
    return document


def _feature_schema(
    decisions: list[dict[str, Any]], provenance: dict[str, Any]
) -> list[dict[str, Any]]:
    """Describe the actual feature fields present in this immutable run."""
    declared_visibility = provenance.get("feature_visibility", {})
    observed: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in decisions:
        for namespace in ("state", "post_state", "features", "search"):
            values = row.get(namespace, {})
            if not isinstance(values, dict):
                continue
            for name, value in values.items():
                observed[(namespace, name)].add(_value_type(value))
    return [
        {
            "namespace": namespace,
            "name": name,
            "types": sorted(types),
            "visibility": (
                declared_visibility.get(name, "public")
                if namespace in {"state", "post_state"}
                else "public"
            ),
        }
        for (namespace, name), types in sorted(observed.items())
    ]


def _value_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _model_bias(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[tuple[int, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in decisions:
        if row["intervention"]:
            continue
        model = row["instruments"][row["player_id"]]
        counts[(row["player_count"], model)][row["map_bin"]] += 1
    distributions: dict[tuple[int, str], dict[str, float]] = {}
    for key, bins in counts.items():
        total = sum(bins.values())
        distributions[key] = {name: value / total for name, value in bins.items()}
    comparisons: list[dict[str, Any]] = []
    player_counts = sorted({key[0] for key in distributions})
    for players in player_counts:
        models = sorted(key[1] for key in distributions if key[0] == players)
        for index, first in enumerate(models):
            for second in models[index + 1 :]:
                comparisons.append(
                    {
                        "player_count": players,
                        "model_a": first,
                        "model_b": second,
                        "visitation_tv": total_variation(
                            distributions[(players, first)], distributions[(players, second)]
                        ),
                    }
                )
    score = statistics.fmean(item["visitation_tv"] for item in comparisons) if comparisons else None
    choices_by_position: dict[tuple[int, str], dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    for row in decisions:
        if row["intervention"]:
            continue
        model = row["instruments"][row["player_id"]]
        choices_by_position[(row["player_count"], row["position_key"])][model][row["map_bin"]] += 1
    agreement_totals: dict[tuple[int, str, str], list[int]] = defaultdict(lambda: [0, 0])
    for (players, _position), model_choices in choices_by_position.items():
        models = sorted(model_choices)
        for index, first in enumerate(models):
            for second in models[index + 1 :]:
                first_counts = model_choices[first]
                second_counts = model_choices[second]
                pairs = sum(first_counts.values()) * sum(second_counts.values())
                agreements = sum(
                    count * second_counts.get(action, 0) for action, count in first_counts.items()
                )
                totals = agreement_totals[(players, first, second)]
                totals[0] += agreements
                totals[1] += pairs
    action_agreement = [
        {
            "player_count": players,
            "model_a": first,
            "model_b": second,
            "shared_decisions": pairs,
            "agreement": agreements / pairs if pairs else 0.0,
        }
        for (players, first, second), (agreements, pairs) in sorted(agreement_totals.items())
    ]
    return {
        "score": min(1.0, score) if score is not None else None,
        "available": bool(comparisons),
        "reason": (
            None if comparisons else "Model bias requires at least two model/profile instruments."
        ),
        "distributions": [
            {"player_count": players, "model": model, "bins": bins}
            for (players, model), bins in sorted(distributions.items())
        ],
        "comparisons": comparisons,
        "action_agreement": action_agreement,
    }


def _strategy_family_evidence(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in decisions if not row["intervention"]]
    family_keys: set[tuple[int, str]] = set()
    numeric_values: dict[tuple[int, str, str], dict[str, list[tuple[float, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    excluded = {"map_bin", "family", "slot", "tile_id", "frontier", "column"}
    for row in eligible:
        instrument = row["instruments"][row["player_id"]]
        reward = row["rewards"].get(row["player_id"], 0.0)
        family_keys.add((row["player_count"], row["action_family"]))
        for feature, value in row["features"].items():
            if feature in excluded or not isinstance(value, (int, float, bool)):
                continue
            numeric_values[(row["player_count"], instrument, feature)][str(row["seed"])].append(
                (float(value), reward)
            )

    families = []
    for players, family in sorted(family_keys):
        strata: dict[Any, dict[str, list[tuple[float, bool]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for row in eligible:
            if row["player_count"] == players:
                instrument = row["instruments"][row["player_id"]]
                strata[instrument][str(row["seed"])].append(
                    (
                        row["rewards"].get(row["player_id"], 0.0),
                        row["action_family"] == family,
                    )
                )
        effect, low, high = stratified_cluster_contrast(dict(strata))
        model_effects = {
            model: stratified_cluster_contrast({model: blocks}, point_only=True)[0]
            for model, blocks in strata.items()
            if any(chosen for pairs in blocks.values() for _, chosen in pairs)
        }
        values = [value for value in model_effects.values() if value is not None]
        families.append(
            {
                "player_count": players,
                "family": family,
                "effect": effect,
                "ci_low": low,
                "ci_high": high,
                "models": model_effects,
                "heterogeneity_range": max(values) - min(values),
            }
        )

    correlation_clusters: dict[tuple[int, str], dict[str, dict[str, list[tuple[float, float]]]]] = (
        defaultdict(dict)
    )
    sample_sizes: dict[tuple[int, str], int] = defaultdict(int)
    for (players, instrument, feature), clusters in numeric_values.items():
        pairs = [pair for cluster_pairs in clusters.values() for pair in cluster_pairs]
        xs = [pair[0] for pair in pairs]
        ys = [pair[1] for pair in pairs]
        if len(pairs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
            continue
        correlation_clusters[(players, feature)][instrument] = clusters
        sample_sizes[(players, feature)] += len(pairs)
    numeric_associations = []
    for (players, feature), clusters_by_model in sorted(correlation_clusters.items()):
        effect, low, high, p_value, correlation_effects = stratified_cluster_correlation(
            clusters_by_model,
            samples=500,
            seed=42 + players,
        )
        if not correlation_effects:
            continue
        independent_seeds = {
            seed for model in correlation_effects for seed in clusters_by_model[model]
        }
        numeric_associations.append(
            {
                "player_count": players,
                "feature": feature,
                "correlation": effect,
                "ci_low": low,
                "ci_high": high,
                "p_value": p_value,
                "sample_size": len(independent_seeds),
                "decision_count": sample_sizes[(players, feature)],
                "independent_blocks": len(independent_seeds),
                "independent_matches": len(independent_seeds),  # Legacy field name.
                "models": correlation_effects,
                "evidence_kind": EvidenceKind.OBSERVED.value,
                "unit": "Pearson correlation of seed means; uncertainty clustered by seed",
            }
        )
    mark_fdr(numeric_associations, effect_key="correlation")
    return {"families": families, "numeric_associations": numeric_associations}


__all__ = ["analyze_store", "persist_analysis"]
