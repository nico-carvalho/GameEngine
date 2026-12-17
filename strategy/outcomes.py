"""Outcome definitions, seat totals and initiative estimates."""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import Any

from strategy.statistics import (
    mean_ci,
)


def summary(matches: list[dict[str, Any]]) -> dict[str, Any]:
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


def outcome_schema(run: dict[str, Any]) -> dict[str, Any]:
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


def outcome_summary(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


def initiative(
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
