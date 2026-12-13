"""Aggregate observed, standardized, causal, and model-bias evidence."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from typing import Any

from strategy.statistics import (
    INITIATIVE_BOOTSTRAP_SAMPLES,
    PRACTICAL_EFFECT_WIN_SHARE,
    benjamini_hochberg,
    cluster_sign_flip_p,
    mean_ci,
    paired_cluster_bootstrap,
    stratified_cluster_contrast,
    stratified_cluster_correlation,
    stratified_cluster_mean,
    total_variation,
)
from strategy.store import StrategyStore
from strategy.types import (
    ClaimStatus,
    EvidenceKind,
    StrategyClaim,
    StrategyExperimentSpec,
    require_supported_run,
)


def analyze_store(
    store: StrategyStore,
    *,
    model: str | None = None,
    profile: str | None = None,
    phase: str | None = None,
    player_count: int | None = None,
    _finalizing: bool = False,
) -> dict[str, Any]:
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
    matches = _load_matches(store)
    decisions = _load_decisions(store)
    _assign_opening_roles(decisions)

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
    outcome_schema = _outcome_schema(run)
    initiative = [row for row in _initiative(matches, decisions) if selected(row["model"])]
    maps = _strategy_maps(
        matches,
        decisions,
        effect_unit=outcome_schema["primary"].get("effect_unit", "legacy reward units"),
        planned_treatments=run["provenance"].get("planned_treatments", {}),
    )
    strategy_families = _strategy_family_evidence(decisions)
    bias = _model_bias(decisions)
    stored_claims = store.rows("SELECT claim_json FROM claims WHERE run_id=?", (run["run_id"],))
    if run["status"] == "complete" and not scoped and not _finalizing:
        claims = [_claim_from_payload(json.loads(row["claim_json"])) for row in stored_claims]
    else:
        claims = _claims(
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
    summary = _summary(matches)
    if model not in (None, "pooled"):
        summary["models"] = [model] if matches else []
    return {
        "run": {k: v for k, v in run.items() if k != "confirmation_finalizing"},
        "analysis_scope": "exploratory_filter" if scoped else "campaign",
        "summary": dict(
            summary,
            excluded_unclean_matches=sum(not row["clean"] for row in matches),
            excluded_intervention_pairs=len(
                _invalid_intervention_pairs(
                    matches, run["provenance"].get("planned_treatments", {})
                )
            ),
        ),
        "outcome_schema": outcome_schema,
        "outcomes": [row for row in _outcome_summary(matches) if selected(row["model"])],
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
    profiles = summary["profiles"]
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
                    "treatment_label": _plain_treatment_label(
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


def _plain_treatment_label(game_key: str, treatment: str, player_count: int) -> str:
    if game_key == "kingdomino" and treatment.startswith("draft_rank:"):
        rank = int(treatment.split(":", 1)[1])
        draft_size = {2: 4, 3: 3, 4: 4}.get(player_count, player_count)
        return f"draft slot {rank} of {draft_size} (0 = lowest-numbered available domino)"
    return treatment.replace("_", " ")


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


def _validate_collection(store: StrategyStore) -> None:
    """Match the compact stored seed/arm plan before one-time finalization."""
    from strategy.runner import StrategyRunner

    run = store.run_payload()
    spec = StrategyExperimentSpec.from_dict(run["spec"])
    planner = StrategyRunner(spec)
    provenance = run["provenance"]
    expected: set[tuple[Any, ...]] = set()
    optional: set[tuple[Any, ...]] = set()
    adaptive = spec.target_ci_half_width is not None
    for block in provenance["seed_schedule"]["blocks"]:
        planned = optional if adaptive and not block["holdout"] else expected
        for players in block.get("player_counts", spec.player_counts):
            arms = [None]
            if block["intervention"]:
                prefix = f"p{players}:seed{block['seed']}:group:"
                arms += [
                    arm
                    for key, values in provenance["planned_treatments"].items()
                    if key.startswith(prefix)
                    for arm in values
                ]
            for _name, lineup in planner._model_lineups(players):
                for budget in (spec.profile, *spec.comparison_profiles):
                    for arm in arms:
                        planned.add(
                            (
                                players,
                                tuple(sorted(lineup.items())),
                                budget,
                                block["seed"],
                                block["holdout"],
                                arm is not None,
                                arm,
                            )
                        )
    actual = []
    for row in store.rows("SELECT * FROM matches"):
        if not row["clean"]:
            raise ValueError("Cannot finalize unclean attempt")
        if not json.loads(row["rewards_json"]):
            raise ValueError("Cannot finalize incomplete match outcomes")
        actual.append(
            (
                row["player_count"],
                tuple(
                    sorted((int(k), v) for k, v in json.loads(row["model_by_seat_json"]).items())
                ),
                row["profile"],
                row["seed"],
                row["holdout"],
                row["intervention"],
                row["treatment"],
            )
        )
    observed = set(actual)
    if len(actual) != len(observed) or observed - optional != expected:
        raise ValueError("Cannot finalize an incomplete or duplicated planned campaign schedule")


def persist_analysis(store: StrategyStore, *, finalize: bool = False) -> dict[str, Any]:
    run = store.run_payload()
    require_supported_run(run)
    if run["status"] in {"complete", "publishing"}:
        # Archived derived claims are immutable; reads must never replace them.
        return analyze_store(store)
    if finalize:
        _validate_collection(store)
    payload = analyze_store(store, _finalizing=finalize)
    run_id = run["run_id"]
    claims = [_claim_from_payload(item) for item in payload["claims"]]
    payload["finalization"] = {
        "complete": finalize,
        "claim_policy": "discovery_only; fixed confirmation; immutable results",
    }
    store.replace_analysis(run_id, payload, claims)
    return payload


def _load_matches(store: StrategyStore) -> list[dict[str, Any]]:
    rows = store.rows("SELECT * FROM matches")
    for row in rows:
        row["models"] = {int(k): v for k, v in json.loads(row["model_by_seat_json"]).items()}
        row["rewards"] = {int(k): float(v) for k, v in json.loads(row["rewards_json"]).items()}
        row["clean"] = (
            bool(row["clean"])
            and set(range(row["player_count"])) <= row["rewards"].keys()
            and all(math.isfinite(v) for v in row["rewards"].values())
        )
        row["state_metrics"] = json.loads(row.get("state_metrics_json") or "{}")
        row["instruments"] = {
            seat: f"{model}@{row['profile']}" for seat, model in row["models"].items()
        }
    return rows


def _load_decisions(store: StrategyStore) -> list[dict[str, Any]]:
    rows = store.rows(
        "SELECT d.*,m.player_count,m.model_by_seat_json,m.rewards_json,m.holdout,"
        "m.intervention,m.block_key,m.profile,m.seed FROM decisions d "
        "JOIN matches m ON m.match_id=d.match_id WHERE m.clean=1"
    )
    for row in rows:
        row["features"] = json.loads(row["action_features_json"])
        row["state"] = json.loads(row["state_features_json"])
        row["post_state"] = json.loads(row["post_state_features_json"])
        row["search"] = json.loads(row["search_json"])
        row["models"] = {int(k): v for k, v in json.loads(row["model_by_seat_json"]).items()}
        row["rewards"] = {int(k): float(v) for k, v in json.loads(row["rewards_json"]).items()}
        row["instruments"] = {
            seat: f"{model}@{row['profile']}" for seat, model in row["models"].items()
        }
        row["map_bin"] = str(row["features"].get("map_bin", row["action_family"]))
    return [
        row
        for row in rows
        if set(range(row["player_count"])) <= row["rewards"].keys()
        and all(math.isfinite(v) for v in row["rewards"].values())
    ]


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


def _summary(matches: list[dict[str, Any]]) -> dict[str, Any]:
    clean = sum(int(row["clean"]) for row in matches)
    return {
        "matches": len(matches),
        "observational_matches": sum(not row["intervention"] for row in matches),
        "intervention_matches": sum(bool(row["intervention"]) for row in matches),
        "clean_rate": clean / len(matches) if matches else 0.0,
        "player_counts": sorted({row["player_count"] for row in matches}),
        "models": sorted({model for row in matches for model in row["models"].values()}),
        "profiles": sorted({row["profile"] for row in matches}),
        "instruments": sorted(
            {instrument for row in matches for instrument in row["instruments"].values()}
        ),
    }


def _outcome_schema(run: dict[str, Any]) -> dict[str, Any]:
    game_key = run.get("spec", {}).get("game_key")
    primary_definition = run.get("provenance", {}).get("outcome_definition", {}).get("primary")
    if primary_definition != "win_share":
        return {
            "primary": {
                "key": "legacy_game_reward",
                "label": "Legacy game reward",
                "interpretation": (
                    "Game-specific reward from a pre-v6 artifact; do not interpret as win probability."
                ),
            },
            "secondary": [],
            "legacy": True,
        }
    secondary = []
    if game_key == "kingdomino":
        secondary = [
            {
                "key": "raw_score",
                "label": "Kingdomino points",
                "interpretation": "Final rules score; diagnostic only, never substituted for winning.",
            },
            {
                "key": "score_margin",
                "label": "Score margin",
                "interpretation": "Player score minus the best opponent score.",
            },
        ]
    elif game_key == "odin":
        secondary = [
            {
                "key": "raw_score",
                "label": "Odin penalty points",
                "interpretation": "Final penalty score; lower is better and diagnostic only.",
            },
            {
                "key": "score_margin",
                "label": "Penalty advantage",
                "interpretation": "Best opponent penalty score minus the player's score.",
            },
        ]
    return {
        "primary": {
            "key": "win_share",
            "label": "Win share",
            "range": [0.0, 1.0],
            "interpretation": "1 = unique win, 0.5 = unresolved draw, 0 = loss.",
            "effect_unit": "win-share units (1.00 = 100 percentage points)",
        },
        "secondary": secondary,
        "legacy": False,
    }


def _outcome_summary(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    values: dict[tuple[int, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    games: dict[tuple[int, str], set[str]] = defaultdict(set)
    for row in matches:
        if row["intervention"] or not row["clean"]:
            continue
        metrics = row.get("state_metrics", {})
        scores = metrics.get("score_by_player", {})
        margins = metrics.get("score_margin_by_player", {})
        for seat in row["models"]:
            instrument = row["instruments"][seat]
            key = (row["player_count"], instrument)
            games[key].add(row["match_id"])
            values[key]["win_share"].append(row["rewards"].get(seat, 0.0))
            raw_score = scores.get(str(seat), scores.get(seat))
            score_margin = margins.get(str(seat), margins.get(seat))
            if raw_score is not None:
                values[key]["raw_score"].append(float(raw_score))
            if score_margin is not None:
                values[key]["score_margin"].append(float(score_margin))
    return [
        {
            "player_count": players,
            "model": model,
            "matches": len(games[(players, model)]),
            "player_outcomes": len(metrics["win_share"]),
            "avg_win_share": statistics.fmean(metrics["win_share"]),
            "avg_raw_score": (
                statistics.fmean(metrics["raw_score"]) if metrics["raw_score"] else None
            ),
            "avg_score_margin": (
                statistics.fmean(metrics["score_margin"]) if metrics["score_margin"] else None
            ),
        }
        for (players, model), metrics in sorted(values.items())
    ]


def _initiative(
    matches: list[dict[str, Any]], decisions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    groups: dict[tuple[int, str, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    top_finishes: dict[tuple[int, str, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in matches:
        if row["intervention"] or not row["clean"]:
            continue
        for seat in row["models"]:
            instrument = row["instruments"][seat]
            key = (row["player_count"], instrument, "seat", str(seat))
            reward = row["rewards"].get(seat, 0.0)
            groups[key][str(row["seed"])].append(reward)
            best = max(row["rewards"].values())
            winners = [player for player, value in row["rewards"].items() if value == best]
            top_finishes[key][str(row["seed"])].append(
                1.0 / len(winners) if seat in winners else 0.0
            )
    seen_levels: set[tuple[str, int, str, str]] = set()
    for row in decisions:
        if row["intervention"]:
            continue
        instrument = row["instruments"][row["player_id"]]
        for feature, dimension in (
            ("draft_position", "draft_priority"),
            ("is_trick_leader", "trick_leadership"),
        ):
            value = row["state"].get(feature)
            if value is None:
                continue
            level = str(value).lower() if isinstance(value, bool) else str(value)
            seen_key = (row["match_id"], row["player_id"], dimension, level)
            if seen_key in seen_levels:
                continue
            seen_levels.add(seen_key)
            key = (row["player_count"], instrument, dimension, level)
            groups[key][str(row["seed"])].append(row["rewards"].get(row["player_id"], 0.0))
            best = max(row["rewards"].values())
            winners = [player for player, value in row["rewards"].items() if value == best]
            top_finishes[key][str(row["seed"])].append(
                1.0 / len(winners) if row["player_id"] in winners else 0.0
            )
    result = []
    for (players, model, dimension, level), blocks in sorted(groups.items()):
        values = [statistics.fmean(items) for items in blocks.values()]
        mean, low, high = mean_ci(values)
        top_rate, top_low, top_high = mean_ci(
            [
                statistics.fmean(items)
                for items in top_finishes[(players, model, dimension, level)].values()
            ]
        )
        result.append(
            {
                "player_count": players,
                "model": model,
                "dimension": dimension,
                "level": level,
                "label": f"{dimension}:{level}",
                "seat": int(level) if dimension == "seat" else None,
                "sample_size": len(values),
                "avg_reward": mean,
                "ci_low": low,
                "ci_high": high,
                "top_rank_rate": top_rate,
                "top_rank_ci_low": top_low,
                "top_rank_ci_high": top_high,
            }
        )
    return result


def _invalid_intervention_pairs(
    matches: list[dict[str, Any]], planned_treatments: dict[str, list[str]] | None
) -> set[tuple[int, str]]:
    by_pair = defaultdict(list)
    for row in matches:
        if row["intervention"]:
            by_pair[(row["player_count"], row["block_key"])].append(row)
    invalid_pairs = set()
    for key, rows in by_pair.items():
        first = rows[0]
        group = first["block_key"].split(":group:")[-1]
        planned = (planned_treatments or {}).get(
            f"p{first['player_count']}:seed{first['seed']}:group:{group}", []
        )
        if (
            any(not row["clean"] for row in rows)
            or len({row["treatment"] for row in rows}) < 2
            or not set(planned) <= {row["treatment"] for row in rows}
        ):
            invalid_pairs.add(key)
    return invalid_pairs


def _strategy_maps(
    matches: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    *,
    effect_unit: str,
    planned_treatments: dict[str, list[str]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    observed, standardized = _observed_maps(decisions)
    causal, causal_standardized = _causal_maps(matches, effect_unit, planned_treatments)
    _mark_fdr(standardized)
    _mark_fdr(causal_standardized, family_size=len(_planned_treatment_family(planned_treatments)))
    return {
        "observed": observed,
        "standardized": standardized,
        "causal": causal,
        "causal_standardized": causal_standardized,
        "difference": _difference_maps(standardized, causal_standardized),
    }


def _observed_maps(
    decisions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seed_values: dict[tuple[int, int, str, int], list[float]] = defaultdict(list)
    seed_seen: set[tuple[str, int, str]] = set()
    for row in decisions:
        if row["intervention"]:
            continue
        seen_key = (row["match_id"], row["player_id"], row["phase"])
        if seen_key in seed_seen:
            continue
        seed_seen.add(seen_key)
        seed_values[(row["player_count"], row["player_id"], row["phase"], row["seed"])].append(
            row["rewards"].get(row["player_id"], 0.0)
        )
    seed_baselines = {key: statistics.fmean(values) for key, values in seed_values.items()}

    observed_values: dict[tuple[int, str, int, str, str], list[tuple[float, float, float, int]]] = (
        defaultdict(list)
    )
    stratum_baselines: dict[tuple[int, str, int, str], dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in decisions:
        if row["intervention"]:
            continue
        model = row["instruments"][row["player_id"]]
        reward = row["rewards"].get(row["player_id"], 0.0)
        best_reward = max(row["rewards"].values())
        winners = [seat for seat, value in row["rewards"].items() if value == best_reward]
        top_rank = 1.0 / len(winners) if row["player_id"] in winners else 0.0
        seed_baseline = seed_baselines[
            (row["player_count"], row["player_id"], row["phase"], row["seed"])
        ]
        adjusted_reward = reward - seed_baseline
        stratum = (row["player_count"], model, row["player_id"], row["phase"])
        key = (*stratum, row["map_bin"])
        observed_values[key].append((reward, adjusted_reward, top_rank, row["seed"]))
        stratum_baselines[stratum][row["seed"]].append(adjusted_reward)

    observed = []
    effects_by_bin: dict[tuple[int, str], list[tuple[str, float]]] = defaultdict(list)
    for (players, model, seat, phase, map_bin), values in sorted(observed_values.items()):
        by_seed = defaultdict(list)
        for reward, adjusted, top_rank, seed in values:
            by_seed[seed].append((reward, adjusted, top_rank))
        raw_values = [statistics.fmean(item[0] for item in block) for block in by_seed.values()]
        adjusted_values = [
            statistics.fmean(item[1] for item in block) for block in by_seed.values()
        ]
        top_rank_values = [
            statistics.fmean(item[2] for item in block) for block in by_seed.values()
        ]
        mean, low, high = mean_ci(raw_values)
        top_rank_rate, top_rank_low, top_rank_high = mean_ci(top_rank_values)
        baseline = statistics.fmean(
            statistics.fmean(values)
            for values in stratum_baselines[(players, model, seat, phase)].values()
        )
        effect = statistics.fmean(adjusted_values) - baseline
        observed.append(
            {
                "player_count": players,
                "model": model,
                "seat": seat,
                "phase": phase,
                "map_bin": map_bin,
                "visits": len(values),
                "independent_blocks": len(by_seed),
                "outcome": mean,
                "ci_low": low,
                "ci_high": high,
                "top_rank_rate": top_rank_rate,
                "top_rank_ci_low": top_rank_low,
                "top_rank_ci_high": top_rank_high,
                "effect": effect,
                "deal_adjusted": True,
            }
        )
        effects_by_bin[(players, map_bin)].append((model, effect))

    def observation_strata(
        players: int, map_bin: str, instrument: str | None = None
    ) -> dict[tuple[str, int, str], dict[str, list[tuple[float, bool]]]]:
        strata: dict[Any, dict[str, list[tuple[float, bool]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for decision in decisions:
            model = decision["instruments"][decision["player_id"]]
            if decision["intervention"] or decision["player_count"] != players:
                continue
            if instrument is not None and model != instrument:
                continue
            key = (model, decision["player_id"], decision["phase"])
            strata[key][str(decision["seed"])].append(
                (
                    decision["rewards"].get(decision["player_id"], 0.0),
                    decision["map_bin"] == map_bin,
                )
            )
        return dict(strata)

    standardized = []
    for (players, map_bin), model_effects in sorted(effects_by_bin.items()):
        cells = observation_strata(players, map_bin)
        mean, low, high = stratified_cluster_contrast(cells)
        contrast_means = {
            model: stratified_cluster_contrast(
                {k: v for k, v in cells.items() if k[0] == model}, point_only=True
            )[0]
            for model in sorted({m for m, _ in model_effects})
        }
        mean_values = [v for v in contrast_means.values() if v is not None]
        supported = [
            blocks
            for blocks in cells.values()
            if any(chosen for pairs in blocks.values() for _, chosen in pairs)
        ]
        standardized.append(
            {
                "player_count": players,
                "map_bin": map_bin,
                "effect": mean,
                "ci_low": low,
                "ci_high": high,
                "models": contrast_means,
                "baseline_blocks": len({k for blocks in supported for k in blocks}),
                "independent_blocks": len(
                    {
                        k
                        for blocks in supported
                        for k, pairs in blocks.items()
                        if any(chosen for _, chosen in pairs)
                    }
                ),
                "heterogeneity_range": max(mean_values) - min(mean_values),
                "heterogeneity_sd": statistics.stdev(mean_values) if len(mean_values) > 1 else 0.0,
            }
        )

    return observed, standardized


def _causal_maps(
    matches: list[dict[str, Any]],
    effect_unit: str,
    planned_treatments: dict[str, list[str]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    invalid_pairs = _invalid_intervention_pairs(matches, planned_treatments)
    intervention_rows = [
        row
        for row in matches
        if row["intervention"]
        and row["clean"]
        and (row["player_count"], row["block_key"]) not in invalid_pairs
    ]
    arms_by_block: dict[tuple[int, str, str], list[tuple[str, float]]] = defaultdict(list)
    for row in intervention_rows:
        actor = row["treatment_player"]
        if actor is None or row["treatment"] is None:
            continue
        model = row["instruments"][actor]
        arms_by_block[(row["player_count"], model, row["block_key"])].append(
            (row["treatment"], row["rewards"].get(actor, 0.0))
        )
    causal_blocks: dict[tuple[int, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    causal_levels: dict[tuple[int, str, str], dict[tuple[str, str], list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    seeds_by_block = {
        (row["player_count"], row["block_key"]): str(row["seed"]) for row in intervention_rows
    }
    for (players, model, block), arms in arms_by_block.items():
        seed = seeds_by_block[(players, block)]
        if len(arms) < 2:
            continue
        for treatment, reward in arms:
            others = [value for other, value in arms if other != treatment]
            if others:
                control = statistics.fmean(others)
                causal_blocks[(players, model, treatment)][seed].append(reward - control)
                causal_levels[(players, model, treatment)][("treatment", seed)].append(reward)
                causal_levels[(players, model, treatment)][("control", seed)].append(control)
    causal = []
    causal_by_bin: dict[
        tuple[int, str], list[tuple[str, float, float | None, float | None, int, float, float]]
    ] = defaultdict(list)
    for (players, model, treatment), by_block in sorted(causal_blocks.items()):
        effect, low, high = paired_cluster_bootstrap(dict(by_block), samples=500)
        assert effect is not None  # Every causal block contains at least one paired outcome.
        sample_size = len(by_block)
        levels = causal_levels[(players, model, treatment)]
        treatment_outcome = statistics.fmean(
            statistics.fmean(values)
            for (kind, _seed), values in levels.items()
            if kind == "treatment"
        )
        control_outcome = statistics.fmean(
            statistics.fmean(values)
            for (kind, _seed), values in levels.items()
            if kind == "control"
        )
        causal.append(
            {
                "player_count": players,
                "model": model,
                "map_bin": treatment,
                "effect": effect,
                "ci_low": low,
                "ci_high": high,
                "sample_size": sample_size,
                "p_value": cluster_sign_flip_p({model: dict(by_block)}),
                "treatment_avg_win_share": treatment_outcome,
                "control_avg_win_share": control_outcome,
                "effect_unit": effect_unit,
            }
        )
        causal_by_bin[(players, treatment)].append(
            (model, effect, low, high, sample_size, treatment_outcome, control_outcome)
        )

    causal_standardized = []
    for (players, treatment), model_effects in sorted(causal_by_bin.items()):
        mean_values = [
            effect for _, effect, _low, _high, _sample_size, _treatment, _control in model_effects
        ]
        strata = {
            model: dict(causal_blocks[(players, model, treatment)])
            for model, *_rest in model_effects
        }
        mean, low, high = stratified_cluster_mean(strata)
        causal_standardized.append(
            {
                "player_count": players,
                "map_bin": treatment,
                "effect": mean,
                "ci_low": low,
                "ci_high": high,
                "models": {
                    model: effect
                    for model, effect, _low, _high, _sample_size, _treatment, _control in model_effects
                },
                "sample_size": len({seed for blocks in strata.values() for seed in blocks}),
                "treatment_avg_win_share": statistics.fmean(
                    treatment_outcome
                    for _model, _effect, _low, _high, _sample_size, treatment_outcome, _control in model_effects
                ),
                "control_avg_win_share": statistics.fmean(
                    control_outcome
                    for _model, _effect, _low, _high, _sample_size, _treatment, control_outcome in model_effects
                ),
                "effect_unit": effect_unit,
                "p_value": cluster_sign_flip_p(strata),
                "test": "paired_seed_sign_flip; symmetric block contrasts",
                "heterogeneity_range": max(mean_values) - min(mean_values),
                "heterogeneity_sd": statistics.stdev(mean_values) if len(mean_values) > 1 else 0.0,
            }
        )

    return causal, causal_standardized


def _difference_maps(
    standardized: list[dict[str, Any]],
    causal_standardized: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    standard_index = {(r["player_count"], r["map_bin"]): r for r in standardized}
    causal_index = {(r["player_count"], r["map_bin"]): r for r in causal_standardized}
    difference = []
    for key in sorted(set(standard_index) | set(causal_index)):
        standard_row = standard_index.get(key, {})
        causal_row = causal_index.get(key, {})
        observed_effect = standard_row.get("effect", 0.0)
        causal_effect = causal_row.get("effect", 0.0)
        instruments = set(standard_row.get("models", {})) | set(causal_row.get("models", {}))
        difference.append(
            {
                "player_count": key[0],
                "map_bin": key[1],
                "observed_effect": observed_effect,
                "causal_effect": causal_effect,
                "difference": observed_effect - causal_effect,
                "models": {
                    instrument: standard_row.get("models", {}).get(instrument, 0.0)
                    - causal_row.get("models", {}).get(instrument, 0.0)
                    for instrument in instruments
                },
            }
        )
    return difference


def _planned_treatment_family(planned: dict[str, list[str]] | None) -> set[tuple[int, str]]:
    return {
        (int(key.split(":", 1)[0][1:]), treatment)
        for key, treatments in (planned or {}).items()
        for treatment in treatments
    }


def _mark_fdr(
    rows: list[dict[str, Any]], *, effect_key: str = "effect", family_size: int = 0
) -> None:
    if not rows:
        return
    # Percentile intervals do not justify a normal-test p-value. Unavailable
    # tests remain in the declared family as non-rejections.
    p_values = [row.get("p_value") for row in rows]
    accepted = benjamini_hochberg(
        [value if value is not None else 1.0 for value in p_values]
        + [1.0] * max(0, family_size - len(rows))
    )[: len(rows)]
    for row, p_value, significant in zip(rows, p_values, accepted, strict=True):
        row["p_value"] = p_value
        row["significant_fdr"] = significant and p_value is not None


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
    _mark_fdr(numeric_associations, effect_key="correlation")
    return {"families": families, "numeric_associations": numeric_associations}


def _confirmation_limits(instruments: int, family: int, player_counts: int) -> dict[str, Any]:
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


def _claims(
    run: dict[str, Any],
    matches: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    maps: dict[str, list[dict[str, Any]]],
    bias: dict[str, Any],
) -> list[StrategyClaim]:
    game_key = run["spec"]["game_key"]
    claims: list[StrategyClaim] = []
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
    required = {
        f"{model}@{profile}"
        for model in spec["model_keys"]
        if model != "random"
        for profile in (spec["profile"], *spec.get("comparison_profiles", []))
    }
    minimum = spec.get("stopping_min_games", 30)
    metadata = spec.get("metadata", {})
    frozen = metadata.get("directions", {})
    policy = run.get("provenance", {}).get("evidence_policy", {})
    confirmatory = (
        confirmatory
        and run.get("provenance", {}).get("parallel_merge", {}).get("planned", True)
        and policy.get("distinct_budgets", True)
        and metadata.get("sampling_plan") != "exploratory"
    )
    player_counts = len(spec.get("player_counts", [2]))
    initiative_alpha = _confirmation_limits(len(required), 0, player_counts)["initiative_alpha"]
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
            and run["spec"].get("target_ci_half_width") is None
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
                bias["score"],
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

    # Retain random controls in descriptive maps, outside the primary contrast.
    matches = [
        r
        for r in matches
        if r["intervention"]
        and r.get("treatment_player") is not None
        and (not required or r["instruments"][r["treatment_player"]] in required)
    ]
    discovery_maps = _strategy_maps(
        [row for row in matches if not row["holdout"]],
        [],
        effect_unit="win_share",
        planned_treatments=run.get("provenance", {}).get("planned_treatments", {}),
    )
    confirmation_maps = _strategy_maps(
        [row for row in matches if row["holdout"]],
        [],
        effect_unit="win_share",
        planned_treatments=run.get("provenance", {}).get("planned_treatments", {}),
    )
    confirmation_family_size = max(
        len(discovery_maps["causal_standardized"]),
        len(_planned_treatment_family(run.get("provenance", {}).get("planned_treatments", {}))),
    )
    limits = _confirmation_limits(len(required), confirmation_family_size, player_counts)
    if any(key in policy and policy[key] != value for key, value in limits.items()):
        raise ValueError("confirmation thresholds differ from the frozen plan")
    if required:
        if any("opening_labels" not in row for row in decisions):
            _assign_opening_roles(decisions)
        decisions = [r for r in decisions if r["instruments"][r["player_id"]] in required]
    opening_observed = _opening_observed_effects(decisions)
    opening_holdout = _opening_observed_effects(decisions, holdout_only=True)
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
            and run["spec"].get("target_ci_half_width") is None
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
                    f"{_plain_treatment_label(game_key, row['map_bin'], row['player_count'])} "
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
                bias["score"],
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


def _assign_opening_roles(decisions: list[dict[str, Any]]) -> None:
    from strategy.adapters.four_in_a_row import response_label

    matches: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in decisions:
        row["opening_labels"] = []
        if not row["intervention"]:
            matches[row["match_id"]].append(row)
    for rows in matches.values():
        ordered = sorted(rows, key=lambda r: r["turn"])
        first = ordered[0]
        labels = [first["map_bin"], f"family:{first['action_family']}"]
        formation = first["features"].get("formation_target")
        if formation is not None:
            labels.append(f"formation:{formation}")
        first["opening_labels"] = labels
        first["opening_role"] = "opener"
        if len(ordered) > 1:
            reply = ordered[1]
            reply["opening_role"] = "reply:" + first["map_bin"]
            if "column" in first["features"] and "column" in reply["features"]:
                reply["opening_labels"] = [
                    response_label(first["features"]["column"], reply["features"]["column"])
                ]
            else:
                reply["opening_labels"] = [f"response:{first['map_bin']}>{reply['map_bin']}"]


def _opening_observed_effects(
    decisions: list[dict[str, Any]], *, holdout_only: bool = False
) -> dict[tuple[int, str], dict[str, Any]]:
    if any("opening_labels" not in row for row in decisions):
        _assign_opening_roles(decisions)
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


def _claim_from_payload(item: dict[str, Any]) -> StrategyClaim:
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


__all__ = ["analyze_store", "persist_analysis"]
