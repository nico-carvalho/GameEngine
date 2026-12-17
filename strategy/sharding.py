"""Parallel strategy campaigns with isolated SQLite shards and one merged run."""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from strategy.analysis import persist_analysis
from strategy.claims import confirmation_limits
from strategy.maps import planned_treatment_family
from strategy.planning import CampaignPlan
from strategy.provenance import provenance as build_provenance
from strategy.publication import publish_run
from strategy.queries import validate_collection
from strategy.runner import StrategyRunner
from strategy.service import StrategyCatalog
from strategy.store import StrategyStore
from strategy.types import StrategyExperimentSpec


@dataclass(frozen=True)
class StrategyShard:
    shard_id: str
    spec: StrategyExperimentSpec
    expected_matches: int
    intervention_arms: int


def plan_parallel_shards(
    spec: StrategyExperimentSpec,
    *,
    total_games: int,
    run_id: str,
    shards_per_player_count: int = 4,
    intervention_arms: int = 4,
    intervention_fraction: float = 0.48,
) -> list[StrategyShard]:
    """Split an exact match budget across player counts and independent seeds."""
    if spec.target_ci_half_width is not None:
        raise ValueError(
            "Exact-budget parallel campaigns do not support precision stopping; use serial discovery"
        )
    if total_games < len(spec.player_counts):
        raise ValueError("total_games must cover every requested player count")
    if shards_per_player_count < 1:
        raise ValueError("shards_per_player_count must be >= 1")
    if not 0.0 <= intervention_fraction < 1.0:
        raise ValueError("intervention_fraction must be in [0, 1)")
    if spec.interventions and intervention_arms < 2:
        raise ValueError("intervention_arms must be >= 2 when interventions are enabled")

    player_targets = _split_total(total_games, len(spec.player_counts))
    shards: list[StrategyShard] = []
    for player_index, (player_count, player_target) in enumerate(
        zip(spec.player_counts, player_targets, strict=True)
    ):
        configurations = len(CampaignPlan(spec).model_lineups(player_count)) * (
            1 + len(spec.comparison_profiles)
        )
        if player_target % configurations:
            raise ValueError(
                f"Budget for {player_count} players must be divisible by {configurations} lineups/profiles"
            )
        per_configuration = player_target // configurations
        if per_configuration < 1:
            raise ValueError("Budget must cover every lineup and profile")
        seed = spec.seed + player_index * 1_000_000
        metadata = dict(spec.metadata, max_intervention_arms=intervention_arms)
        probe = replace(
            spec,
            player_counts=(player_count,),
            seed=seed,
            games_per_configuration=per_configuration,
            metadata=metadata,
        )
        arm_count = (
            len(CampaignPlan(probe).opening_arms(player_count, seed)) if spec.interventions else 0
        )
        blocks = (
            min(
                per_configuration // (arm_count + 1),
                round(per_configuration * intervention_fraction) // arm_count,
            )
            if arm_count
            else 0
        )
        metadata["intervention_blocks"] = blocks
        parent = replace(
            probe, games_per_configuration=per_configuration - blocks * arm_count, metadata=metadata
        )
        planner = CampaignPlan(parent)
        schedule = planner.seed_plan()
        frozen_arms = {
            str(block_seed): [
                {
                    "treatment": treatment,
                    "group": group,
                    "actions": [planner.adapter.safe_action(action) for action in actions],
                }
                for treatment, group, actions in planner.opening_arms(player_count, block_seed)
            ]
            for block_seed, _held, intervene in schedule
            if intervene
        }
        actual = configurations * (len(schedule) + sum(len(arms) for arms in frozen_arms.values()))
        if actual != player_target:
            raise ValueError(
                f"Exact budget {player_target} cannot represent seed-dependent arms ({actual}); adjust intervention settings"
            )
        offset = 0
        for shard_index, size in enumerate(
            _split_total(len(schedule), min(shards_per_player_count, len(schedule)))
        ):
            selected = schedule[offset : offset + size]
            offset += size
            shard_metadata = dict(
                metadata,
                sampling_plan="parallel_shard",
                parent_run_id=run_id,
                seed_blocks=[
                    {"seed": number, "holdout": held, "intervention": intervene}
                    for number, held, intervene in selected
                ],
                planned_opening_arms={
                    str(number): frozen_arms[str(number)]
                    for number, _, intervene in selected
                    if intervene
                },
            )
            shard_spec = replace(
                parent, games_per_configuration=size, seed=selected[0][0], metadata=shard_metadata
            )
            expected = CampaignPlan(shard_spec).execution_plan()["estimated_total_matches"]
            shard_metadata["requested_shard_matches"] = expected
            shards.append(
                StrategyShard(
                    f"{run_id}-p{player_count}-s{shard_index + 1}", shard_spec, expected, arm_count
                )
            )
    if sum(shard.expected_matches for shard in shards) != total_games:
        raise AssertionError("parallel shard plan does not match the requested total")
    return shards


def run_parallel_strategy(
    spec: StrategyExperimentSpec,
    *,
    total_games: int,
    output_dir: str | Path = "artifacts/strategy",
    run_id: str,
    workers: int | None = None,
    shards_per_player_count: int = 4,
    intervention_arms: int = 4,
    intervention_fraction: float = 0.48,
) -> dict[str, Any]:
    """Run isolated shards concurrently, merge their events, then analyze once."""
    destination = Path(output_dir) / run_id
    if destination.exists():
        raise FileExistsError(f"strategy run already exists: {destination}")
    shards = plan_parallel_shards(
        spec,
        total_games=total_games,
        run_id=run_id,
        shards_per_player_count=shards_per_player_count,
        intervention_arms=intervention_arms,
        intervention_fraction=intervention_fraction,
    )
    shard_root = destination / ".shards"
    worker_count = max(1, min(workers or (os.cpu_count() or 1), len(shards)))
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=worker_count) as pool:
        futures = {
            pool.submit(
                _run_strategy_shard,
                shard.spec.to_dict(),
                str(shard_root),
                shard.shard_id,
            ): shard
            for shard in shards
        }
        for future in as_completed(futures):
            result = future.result()
            expected = futures[future].expected_matches
            if result["matches"] != expected:
                raise RuntimeError(
                    f"{result['run_id']} produced {result['matches']} matches; expected {expected}"
                )
            result["spec_sha256"] = _spec_hash(futures[future].spec)
            results.append(result)

    ordered_results = sorted(results, key=lambda row: row["run_id"])
    actual_total = sum(int(row["matches"]) for row in ordered_results)
    if actual_total != total_games:
        raise RuntimeError(f"parallel campaign produced {actual_total} matches, not {total_games}")
    metadata = dict(spec.metadata)
    metadata.update(
        {
            "sampling_plan": "parallel_merged_campaign",
            "requested_total_games": total_games,
            "actual_total_games": actual_total,
            "workers": worker_count,
            "shards": [
                {
                    "run_id": result["run_id"],
                    "matches": result["matches"],
                    "database_sha256": result["database_sha256"],
                    "spec_sha256": result["spec_sha256"],
                }
                for result in ordered_results
            ],
        }
    )
    merged_spec = replace(
        spec,
        games_per_configuration=max(shard.spec.games_per_configuration for shard in shards),
        metadata=metadata,
    )
    return merge_strategy_shards(
        merged_spec,
        [Path(result["store_path"]) for result in ordered_results],
        destination=destination,
        run_id=run_id,
    )


def merge_strategy_shards(
    spec: StrategyExperimentSpec,
    shard_paths: list[Path],
    *,
    destination: Path,
    run_id: str,
) -> dict[str, Any]:
    """Merge completed event stores without sharing SQLite writes between workers."""
    store_path = destination / "run.sqlite"
    if store_path.exists():
        raise FileExistsError(f"merged strategy store already exists: {store_path}")
    expected_provenance = build_provenance(spec)
    combined_treatments = {}
    combined_seed_blocks = []
    records = spec.metadata.get("shards", [])
    expected = {record["run_id"]: record for record in records}
    planned = "shards" in spec.metadata or "requested_total_games" in spec.metadata
    if not shard_paths or (
        planned and (len(expected) != len(records) or len(expected) != len(shard_paths))
    ):
        raise ValueError("Missing or duplicate strategy shards")
    digests = {}
    seen = set()
    total = 0
    for shard_path in shard_paths:
        if not shard_path.is_file() or shard_path.name != "run.sqlite":
            raise ValueError("Missing shard database")
        with StrategyStore(shard_path) as source:
            source.connection.execute("BEGIN")
            integrity = StrategyCatalog._integrity(source)
            if not integrity["verified"]:
                raise ValueError("Cannot merge shard with invalid integrity")
            digest = integrity["files"]["run.sqlite"]["actual"]
            digests[shard_path] = digest
            source_run = source.run_payload()
            source_id = source_run["run_id"]
            child = StrategyExperimentSpec.from_dict(source_run["spec"])
            count = source.rows("SELECT count(*) AS n FROM matches")[0]["n"]
            total += count
            if source_id in seen:
                raise ValueError("Duplicate strategy shard")
            seen.add(source_id)
            if planned:
                record = expected.get(source_id)
                if (
                    not record
                    or record["matches"] != count
                    or record.get("database_sha256") != digest
                    or child.metadata.get("parent_run_id") != run_id
                    or record.get("spec_sha256") != _spec_hash(child)
                ):
                    raise ValueError("Strategy shard differs from frozen parent plan")
            elif child.metadata.get("parent_run_id") is not None:
                raise ValueError("Managed shards require the frozen parent plan")
            if not set(child.player_counts) <= set(spec.player_counts) or any(
                getattr(child, key) != getattr(spec, key)
                for key in (
                    "model_keys",
                    "profile",
                    "comparison_profiles",
                    "rotate_seats",
                    "holdout_fraction",
                    "interventions",
                    "determinization_worlds",
                    "max_turns",
                )
            ):
                raise ValueError("Incompatible strategy shard specification")
            validate_collection(source)
            if source_run["status"] != "complete":
                raise ValueError("Cannot merge incomplete shards")
            if source_run["spec"]["game_key"] != spec.game_key:
                raise ValueError("Cannot merge shards for different games")
            combined_treatments.update(source_run["provenance"].get("planned_treatments", {}))
            for block in source_run["provenance"].get("seed_schedule", {}).get("blocks", []):
                combined_seed_blocks.append(
                    dict(block, player_counts=source_run["spec"]["player_counts"])
                )
            for key in (
                "source_fingerprint",
                "artifact_versions",
                "weights_fingerprint",
                "python",
                "budget_profiles",
            ):
                if source_run["provenance"].get(key) != expected_provenance.get(key):
                    raise ValueError(f"Incompatible shard provenance: {key}")
    if planned:
        if total != spec.metadata.get("requested_total_games") or total != spec.metadata.get(
            "actual_total_games"
        ):
            raise ValueError("Merged match count differs from frozen parent budget")
    elif total != CampaignPlan(spec).execution_plan()["estimated_total_matches"]:
        raise ValueError("Incomplete ad hoc merge")
    destination.mkdir(parents=True, exist_ok=True)
    provenance = expected_provenance

    policy = provenance["evidence_policy"]
    policy.update(
        confirmation_limits(
            len(policy["required_instruments"]),
            len(planned_treatment_family(combined_treatments)),
            len(spec.player_counts),
        )
    )
    provenance["planned_treatments"] = combined_treatments
    provenance["seed_schedule"]["blocks"] = combined_seed_blocks
    provenance["parallel_merge"] = {
        "shard_count": len(shard_paths),
        "planned": planned,
        "shard_databases": [{"path": str(path), "sha256": digests[path]} for path in shard_paths],
    }
    (destination / "manifest.json").write_text(
        json.dumps(
            {"run_id": run_id, "spec": spec.to_dict(), "provenance": provenance},
            indent=2,
        ),
        encoding="utf-8",
    )
    with StrategyStore(store_path, create=True) as destination_store:
        destination_store.begin_run(run_id, spec, provenance)
        try:
            for shard_path in shard_paths:
                _copy_shard(destination_store, shard_path, run_id, digests[shard_path])
            analysis = persist_analysis(destination_store, finalize=True)
        except Exception:
            destination_store.finish_run(run_id, "failed")
            raise
        publish_run(destination_store, analysis, run_id)
    return analysis


def _run_strategy_shard(
    spec_payload: dict[str, Any], output_dir: str, run_id: str
) -> dict[str, Any]:
    spec = StrategyExperimentSpec.from_dict(spec_payload)
    runner = StrategyRunner(spec, output_dir=output_dir, run_id=run_id)
    analysis = runner.run()
    return {
        "run_id": run_id,
        "matches": int(analysis["summary"]["matches"]),
        "store_path": str(runner.store_path),
        "database_sha256": json.loads(
            (runner.run_dir / "integrity.json").read_text(encoding="utf-8")
        )["run_sqlite_sha256"],
    }


def _copy_shard(destination: StrategyStore, shard_path: Path, run_id: str, digest: str) -> None:
    with StrategyStore(shard_path) as source:
        source.connection.execute("BEGIN")
        if source.snapshot_hash() != digest:
            raise ValueError("Shard changed since verification")
        matches = source.rows(
            "SELECT match_id,game_key,player_count,seed,block_key,profile,"
            "model_by_seat_json,winner,rewards_json,turns,state_metrics_json,clean,"
            "holdout,intervention,"
            "treatment,treatment_player,treatment_action_json,treatment_actions_json FROM matches"
        )
        decisions = source.rows(
            "SELECT match_id,turn,player_id,agent_label,phase,action_json,action_family,"
            "position_key,legal_count,legal_actions_json,elapsed_sec,state_features_json,"
            "post_state_features_json,action_features_json,search_json FROM decisions"
        )
        chance_events = source.rows("SELECT match_id,turn,action_json FROM chance_events")
    with destination.connection:
        destination.connection.executemany(
            "INSERT INTO matches(match_id,run_id,game_key,player_count,seed,block_key,profile,"
            "model_by_seat_json,winner,rewards_json,turns,state_metrics_json,clean,holdout,"
            "intervention,treatment,"
            "treatment_player,treatment_action_json,treatment_actions_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                (
                    row["match_id"],
                    run_id,
                    row["game_key"],
                    row["player_count"],
                    row["seed"],
                    row["block_key"],
                    row["profile"],
                    row["model_by_seat_json"],
                    row["winner"],
                    row["rewards_json"],
                    row["turns"],
                    row["state_metrics_json"],
                    row["clean"],
                    row["holdout"],
                    row["intervention"],
                    row["treatment"],
                    row["treatment_player"],
                    row["treatment_action_json"],
                    row["treatment_actions_json"],
                )
                for row in matches
            ),
        )
        destination.connection.executemany(
            "INSERT INTO decisions(match_id,turn,player_id,agent_label,phase,action_json,"
            "action_family,position_key,legal_count,legal_actions_json,elapsed_sec,"
            "state_features_json,post_state_features_json,action_features_json,search_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (tuple(row.values()) for row in decisions),
        )
        destination.connection.executemany(
            "INSERT INTO chance_events(match_id,turn,action_json) VALUES (?,?,?)",
            (tuple(row.values()) for row in chance_events),
        )


def _split_total(total: int, buckets: int) -> list[int]:
    quotient, remainder = divmod(total, buckets)
    return [quotient + (index < remainder) for index in range(buckets)]


def _spec_hash(spec: StrategyExperimentSpec) -> str:
    return hashlib.sha256(json.dumps(spec.to_dict(), sort_keys=True).encode()).hexdigest()


__all__ = [
    "StrategyShard",
    "merge_strategy_shards",
    "plan_parallel_shards",
    "run_parallel_strategy",
]
