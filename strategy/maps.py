"""Observed and paired causal maps with family-wide error control."""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any

from strategy.statistics import (
    benjamini_hochberg,
    cluster_sign_flip_p,
    mean_ci,
    paired_cluster_bootstrap,
    stratified_cluster_contrast,
    stratified_cluster_mean,
)


def invalid_intervention_pairs(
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


def strategy_maps(
    matches: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    *,
    effect_unit: str,
    planned_treatments: dict[str, list[str]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    observed, standardized = observed_maps(decisions)
    causal, causal_standardized = causal_maps(matches, effect_unit, planned_treatments)
    mark_fdr(standardized)
    mark_fdr(causal_standardized, family_size=len(planned_treatment_family(planned_treatments)))
    return {
        "observed": observed,
        "standardized": standardized,
        "causal": causal,
        "causal_standardized": causal_standardized,
        "difference": difference_maps(standardized, causal_standardized),
    }


def observed_maps(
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


def causal_maps(
    matches: list[dict[str, Any]],
    effect_unit: str,
    planned_treatments: dict[str, list[str]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    invalid_pairs = invalid_intervention_pairs(matches, planned_treatments)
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


def difference_maps(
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


def planned_treatment_family(planned: dict[str, list[str]] | None) -> set[tuple[int, str]]:
    return {
        (int(key.split(":", 1)[0][1:]), treatment)
        for key, treatments in (planned or {}).items()
        for treatment in treatments
    }


def mark_fdr(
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
