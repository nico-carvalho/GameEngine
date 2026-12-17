"""Run and inspect General Game Strategy Atlas experiments."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

from strategy.analysis import analyze_store, persist_analysis
from strategy.planning import freeze_comparisons
from strategy.presets import GLOBAL_PRESETS, atlas_preset, strategy_preset
from strategy.runner import StrategyRunner
from strategy.service import StrategyCatalog
from strategy.sharding import run_parallel_strategy
from strategy.store import StrategyStore
from strategy.types import StrategyExperimentSpec


def main() -> None:
    parser = argparse.ArgumentParser(description="General Game Strategy Atlas")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="run a preset or JSON specification")
    run_parser.add_argument("--game", choices=tuple(GLOBAL_PRESETS))
    run_parser.add_argument("--spec", type=Path)
    run_parser.add_argument("--games", type=int, default=None)
    run_parser.add_argument("--models", help="comma-separated model keys")
    run_parser.add_argument("--player-counts", help="comma-separated native player counts")
    run_parser.add_argument("--determinization-worlds", type=int)
    run_parser.add_argument("--max-intervention-arms", type=int)
    run_parser.add_argument("--intervention-blocks", type=int)
    run_parser.add_argument("--atlas-budget", action="store_true")
    run_parser.add_argument("--output-dir", default="artifacts/strategy")
    run_parser.add_argument("--no-interventions", action="store_true")
    run_parser.add_argument("--target-ci", type=float, help="optional CI half-width stop")
    run_parser.add_argument("--min-games", type=int, help="minimum games before CI stopping")
    run_parser.add_argument(
        "--resume-run", help="resume an interrupted run id without mutating completed artifacts"
    )
    run_parser.add_argument("--run-id", help="stable id for a new resumable campaign")

    parallel_parser = sub.add_parser(
        "run-parallel", help="run isolated SQLite shards in parallel and merge them"
    )
    parallel_parser.add_argument("--game", choices=tuple(GLOBAL_PRESETS), required=True)
    parallel_parser.add_argument("--total-games", type=int, required=True)
    parallel_parser.add_argument("--models", default="heuristic")
    parallel_parser.add_argument("--player-counts")
    parallel_parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parallel_parser.add_argument("--shards-per-player-count", type=int, default=4)
    parallel_parser.add_argument("--intervention-arms", type=int, default=4)
    parallel_parser.add_argument("--intervention-fraction", type=float, default=0.48)
    parallel_parser.add_argument("--no-interventions", action="store_true")
    parallel_parser.add_argument("--output-dir", default="artifacts/strategy")
    parallel_parser.add_argument("--run-id", required=True)

    plan_parser = sub.add_parser("plan", help="print a preset sampling plan without running it")
    plan_parser.add_argument("--game", choices=tuple(GLOBAL_PRESETS), required=True)
    plan_parser.add_argument("--atlas-budget", action="store_true")

    list_parser = sub.add_parser("list", help="list stored runs")
    list_parser.add_argument("--output-dir", default="artifacts/strategy")

    inspect_parser = sub.add_parser("inspect", help="print one run analysis")
    inspect_parser.add_argument("run_id")
    inspect_parser.add_argument("--output-dir", default="artifacts/strategy")

    verify_parser = sub.add_parser("verify", help="verify hashes and replay every match")
    verify_parser.add_argument("run_id")
    verify_parser.add_argument("--output-dir", default="artifacts/strategy")

    confirm_parser = sub.add_parser(
        "confirm", help="run a fresh holdout confirmation for promising claims"
    )
    confirm_parser.add_argument("run_id")
    confirm_parser.add_argument("--output-dir", default="artifacts/strategy")
    confirm_parser.add_argument(
        "--target-ci", type=float, help="exploratory precision stopping only"
    )
    confirm_parser.add_argument("--max-games", type=int)

    rebuild = sub.add_parser("rebuild", help="rebuild aggregates and claims")
    rebuild.add_argument("database", type=Path)
    rebuild.add_argument("--output", type=Path, required=True)
    migrate = sub.add_parser("migrate", help="migrate an unfinished strategy store")
    migrate.add_argument("database", type=Path)

    args = parser.parse_args()
    if args.command == "run":
        if args.run_id and args.resume_run:
            raise SystemExit("--run-id and --resume-run are mutually exclusive")
        spec = _load_spec(args)
        analysis = StrategyRunner(
            spec, output_dir=args.output_dir, run_id=args.resume_run or args.run_id
        ).run(resume=bool(args.resume_run))
        print(json.dumps(analysis["run"] | {"summary": analysis["summary"]}, indent=2))
    elif args.command == "run-parallel":
        base = strategy_preset(args.game, games=1)
        models = tuple(model.strip() for model in args.models.split(",") if model.strip())
        player_counts = (
            tuple(int(value) for value in args.player_counts.split(",") if value.strip())
            if args.player_counts
            else base.player_counts
        )
        spec = replace(
            base,
            model_keys=models,
            player_counts=player_counts,
            comparison_profiles=(),
            interventions=not args.no_interventions,
        )
        analysis = run_parallel_strategy(
            spec,
            total_games=args.total_games,
            output_dir=args.output_dir,
            run_id=args.run_id,
            workers=args.workers,
            shards_per_player_count=args.shards_per_player_count,
            intervention_arms=args.intervention_arms,
            intervention_fraction=args.intervention_fraction,
        )
        print(json.dumps(analysis["run"] | {"summary": analysis["summary"]}, indent=2))
    elif args.command == "plan":
        spec = atlas_preset(args.game) if args.atlas_budget else strategy_preset(args.game)
        print(json.dumps(StrategyRunner(spec).execution_plan(), indent=2))
    elif args.command == "list":
        print(json.dumps(StrategyCatalog(args.output_dir).list_runs(), indent=2))
    elif args.command == "inspect":
        print(json.dumps(StrategyCatalog(args.output_dir).get_run(args.run_id), indent=2))
    elif args.command == "verify":
        report = StrategyCatalog(args.output_dir).verify_run(args.run_id)
        print(json.dumps(report, indent=2))
        if not report["verified"]:
            raise SystemExit(1)
    elif args.command == "confirm":
        catalog = StrategyCatalog(args.output_dir)
        if not catalog.verify_run(args.run_id)["verified"]:
            raise SystemExit("confirmation requires verified source artifacts and replay")
        source = catalog.get_run(args.run_id)
        if source["historical"] or not source["integrity"]["verified"]:
            raise SystemExit("confirmation requires a current verified source")
        base = StrategyExperimentSpec.from_dict(source["run"]["spec"])
        promising = [
            claim
            for claim in source["claims"]
            if claim["question_key"] == "opening"
            and claim["status"] != "rejected"
            and abs(claim["effect"]) >= 0.03
            and claim.get("sensitivity", {}).get("treatment")
        ]
        if not promising:
            raise SystemExit("no promising causal opening claim to confirm")
        maximum = int(base.games_per_configuration * base.confirmatory_multiplier)
        games = min(maximum, args.max_games) if args.max_games else maximum
        metadata = dict(base.metadata)
        for key in (
            "seed_blocks",
            "planned_opening_arms",
            "shards",
            "requested_total_games",
            "actual_total_games",
            "workers",
        ):
            metadata.pop(key, None)
        metadata["confirmation_source"] = {
            key: source["run"]["provenance"][key]
            for key in (
                "source_fingerprint",
                "weights_fingerprint",
                "artifact_versions",
                "budget_profiles",
            )
        }
        if args.target_ci is not None:
            print("Exploratory precision stopping, ineligible for confirmation")
        metadata.update(
            {
                "sampling_plan": "confirmatory" if args.target_ci is None else "exploratory",
                "directions": {
                    f"{claim['player_count']}:{claim['sensitivity']['treatment']}": 1
                    if claim["effect"] > 0
                    else -1
                    for claim in promising
                },
                "effect_unit": "win_share",
                "confirmatory_of": args.run_id,
                "intervention_blocks": games,
                "treatments": sorted({claim["sensitivity"]["treatment"] for claim in promising}),
            }
        )
        metadata["comparison_groups"] = freeze_comparisons(
            source["run"]["provenance"]["planned_treatments"], metadata["directions"]
        )
        spec = replace(
            base,
            games_per_configuration=games,
            seed=max(
                base.seed + 1_000_000,
                1
                + max(
                    block["seed"]
                    for block in source["run"]["provenance"]["seed_schedule"]["blocks"]
                ),
            ),
            target_ci_half_width=args.target_ci,
            metadata=metadata,
        )
        analysis = StrategyRunner(spec, output_dir=args.output_dir).run()
        print(json.dumps(analysis["run"] | {"summary": analysis["summary"]}, indent=2))
    elif args.command == "rebuild":
        with StrategyStore(args.database) as store:
            rebuilt = analyze_store(store)
        args.output.write_text(json.dumps(rebuilt, indent=2), encoding="utf-8")
        print(json.dumps({"output": str(args.output), "run": rebuilt["run"]}, indent=2))
    elif args.command == "migrate":
        with StrategyStore(args.database) as store:
            if store.run_payload()["status"] in {"complete", "publishing"}:
                raise SystemExit(
                    "Published or finalized stores are immutable. Start a compatible run."
                )
            migration = store.migrate()
            analysis = persist_analysis(store)
        print(json.dumps({"migration": migration, "run": analysis["run"]}, indent=2))


def _load_spec(args: argparse.Namespace) -> StrategyExperimentSpec:
    if args.resume_run and not args.spec and not args.game:
        manifest = Path(args.output_dir) / args.resume_run / "manifest.json"
        if not manifest.exists():
            raise SystemExit(f"unknown strategy run: {args.resume_run}")
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        return _apply_run_overrides(StrategyExperimentSpec.from_dict(payload["spec"]), args)
    if args.spec:
        return _apply_run_overrides(
            StrategyExperimentSpec.from_dict(json.loads(args.spec.read_text(encoding="utf-8"))),
            args,
        )
    if not args.game:
        raise SystemExit("run requires --game or --spec")
    if args.atlas_budget:
        spec = atlas_preset(args.game)
        if args.games is not None:
            spec = replace(spec, games_per_configuration=args.games)
        return _apply_run_overrides(spec, args)
    return _apply_run_overrides(strategy_preset(args.game, games=args.games), args)


def _apply_run_overrides(
    spec: StrategyExperimentSpec, args: argparse.Namespace
) -> StrategyExperimentSpec:
    updates = {}
    if args.target_ci is not None:
        updates["target_ci_half_width"] = args.target_ci
    if args.min_games is not None:
        updates["stopping_min_games"] = args.min_games
    if args.no_interventions:
        updates["interventions"] = False
    if args.models:
        updates["model_keys"] = tuple(
            model.strip() for model in args.models.split(",") if model.strip()
        )
    if args.player_counts:
        updates["player_counts"] = tuple(
            int(value) for value in args.player_counts.split(",") if value.strip()
        )
    if args.determinization_worlds is not None:
        updates["determinization_worlds"] = args.determinization_worlds
    metadata = dict(spec.metadata)
    if args.max_intervention_arms is not None:
        metadata["max_intervention_arms"] = args.max_intervention_arms
    if args.intervention_blocks is not None:
        metadata["intervention_blocks"] = args.intervention_blocks
    if args.games is not None and spec.metadata.get("sampling_plan") == "global_atlas":
        metadata["budget_override"] = args.games
    if metadata != spec.metadata:
        updates["metadata"] = metadata
    return replace(spec, **updates) if updates else spec


if __name__ == "__main__":
    main()
