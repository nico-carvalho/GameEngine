"""Decode SQLite rows for analysis and validate collected schedules."""

from __future__ import annotations

import json
import math
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from strategy.contracts import DecisionData, MatchData, SeatData
from strategy.planning import CampaignPlan
from strategy.store import StrategyStore
from strategy.types import (
    StrategyExperimentSpec,
)


def _object(row: dict[str, Any], column: str) -> dict[str, Any]:
    value = json.loads(row[column])
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {column} for match {row['match_id']}")
    return value


def _seats(row: dict[str, Any]) -> SeatData:
    models = {int(k): v for k, v in _object(row, "model_by_seat_json").items()}
    if not all(isinstance(model, str) for model in models.values()):
        raise ValueError(f"Invalid model name for match {row['match_id']}")
    return {
        "models": models,
        "rewards": {int(k): float(v) for k, v in _object(row, "rewards_json").items()},
        "instruments": {seat: f"{model}@{row['profile']}" for seat, model in models.items()},
    }


def _match_data(row: dict[str, Any]) -> MatchData:
    seats = _seats(row)
    rewards = seats["rewards"]
    return {
        **seats,
        "clean": bool(row["clean"])
        and set(range(row["player_count"])) <= rewards.keys()
        and all(math.isfinite(v) for v in rewards.values()),
        "state_metrics": _object(row, "state_metrics_json")
        if row.get("state_metrics_json")
        else {},
    }


def _decision_data(row: dict[str, Any]) -> DecisionData:
    features = _object(row, "action_features_json")
    return {
        "features": features,
        "state": _object(row, "state_features_json"),
        "post_state": _object(row, "post_state_features_json"),
        "search": _object(row, "search_json"),
        **_seats(row),
        "map_bin": str(features.get("map_bin", row["action_family"])),
    }


def load_matches(store: StrategyStore) -> list[dict[str, Any]]:
    rows = store.rows("SELECT * FROM matches")
    for row in rows:
        row.update(_match_data(row))
    return rows


def load_decisions(store: StrategyStore) -> list[dict[str, Any]]:
    rows = store.rows(
        "SELECT d.*,m.player_count,m.model_by_seat_json,m.rewards_json,m.holdout,"
        "m.intervention,m.block_key,m.profile,m.seed FROM decisions d "
        "JOIN matches m ON m.match_id=d.match_id WHERE m.clean=1"
    )
    for row in rows:
        row.update(_decision_data(row))
    return [
        row
        for row in rows
        if set(range(row["player_count"])) <= row["rewards"].keys()
        and all(math.isfinite(v) for v in row["rewards"].values())
    ]


def validate_collection(store: StrategyStore) -> None:
    """Match the compact stored seed/arm plan before one-time finalization."""

    run = store.run_payload()
    spec = StrategyExperimentSpec.from_dict(run["spec"])
    planner = CampaignPlan(spec)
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
            for _name, lineup in planner.model_lineups(players):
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
    for row in load_matches(store):
        if not row["clean"]:
            raise ValueError("Cannot finalize unclean attempt")
        if not row["rewards"]:
            raise ValueError("Cannot finalize incomplete match outcomes")
        actual.append(
            (
                row["player_count"],
                tuple(sorted(row["models"].items())),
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


@dataclass(frozen=True)
class MatchDetails:
    match: dict[str, Any]
    decisions: list[dict[str, Any]]
    chance: list[dict[str, Any]]
    continuations: dict[tuple[str, str], list[float]]
    instrument_continuations: dict[tuple[str, str, str], list[float]]
    models: dict[str, str]


def load_match_details(
    store: StrategyStore, match_id: str, *, supported: bool, profile_aliases: Collection[str] = ()
) -> MatchDetails:
    """Load historical move details without mixing incompatible continuations."""
    matches = store.rows("SELECT * FROM matches WHERE match_id=?", (match_id,))
    if not matches:
        raise KeyError(match_id)
    decisions = store.rows("SELECT * FROM decisions WHERE match_id=? ORDER BY turn", (match_id,))
    chance = store.rows("SELECT * FROM chance_events WHERE match_id=? ORDER BY turn", (match_id,))
    continuation_rows = (
        store.rows(
            "WITH target_positions AS ("
            "SELECT DISTINCT position_key FROM decisions WHERE match_id=?"
            ") SELECT d.position_key,d.action_json,d.player_id,m.rewards_json,"
            "m.profile,m.model_by_seat_json "
            "FROM decisions d JOIN matches m ON m.match_id=d.match_id "
            "JOIN target_positions t ON t.position_key=d.position_key "
            "WHERE m.clean=1",
            (match_id,),
        )
        if decisions and supported
        else []
    )
    continuations: dict[tuple[str, str], list[float]] = {}
    instrument_continuations: dict[tuple[str, str, str], list[float]] = {}
    for row in continuation_rows:
        rewards = json.loads(row["rewards_json"])
        key = (row["position_key"], row["action_json"])
        reward = float(rewards.get(str(row["player_id"]), 0.0))
        if row["profile"] not in profile_aliases:
            continuations.setdefault(key, []).append(reward)
        elif row["profile"] == matches[0]["profile"]:
            # A timed search under an alias may have explored a unique action.
            # Keep its own evidence visible without adding a pooled sample.
            continuations.setdefault(key, [])
        else:
            continue
        models = json.loads(row["model_by_seat_json"])
        instrument = f"{models[str(row['player_id'])]}@{row['profile']}"
        instrument_continuations.setdefault((*key, instrument), []).append(reward)
    match_models = json.loads(matches[0]["model_by_seat_json"])
    for decision in decisions:
        decision["legal_actions"] = json.loads(decision["legal_actions_json"])
        decision["post_state_features"] = json.loads(decision["post_state_features_json"])
        decision["search"] = json.loads(decision["search_json"])
        # Older PIMC captures reused the preceding search on forced moves.
        # Preserve the stored artifact, but do not display that stale PV.
        if decision["legal_count"] == 1:
            search = decision["search"]
            variation = search.get("principal_variation") or []
            chosen = json.loads(decision["action_json"])
            scores = search.get("action_scores", [])
            if (variation and variation[0] != chosen) or any(
                score.get("action") != chosen for score in scores
            ):
                decision["search"] = {"unavailable_reason": "stale forced-move capture"}
    return MatchDetails(
        matches[0], decisions, chance, continuations, instrument_continuations, match_models
    )
