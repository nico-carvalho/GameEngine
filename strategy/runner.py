"""Collect and resume observational and opening-intervention matches."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from agents.defaults import (
    ALL_PROFILES,
    create_agent,
)
from experiments.match_runner import run_match
from games.registry import make_game
from strategy.analysis import persist_analysis
from strategy.maps import strategy_maps
from strategy.observer import DecisionObserver
from strategy.planning import MONOLITHIC_ANALYSIS_MATCH_LIMIT as MONOLITHIC_ANALYSIS_MATCH_LIMIT
from strategy.planning import CampaignPlan
from strategy.planning import _is_holdout as _is_holdout
from strategy.planning import freeze_comparisons as freeze_comparisons
from strategy.provenance import provenance as _provenance
from strategy.provenance import source_fingerprint
from strategy.publication import publish_run as publish_run
from strategy.publication import write_run_artifacts as write_run_artifacts
from strategy.queries import load_matches
from strategy.recovery import recover_publication
from strategy.statistics import (
    mean_ci,
)
from strategy.store import StrategyStore
from strategy.types import StrategyExperimentSpec

_source_fingerprint = source_fingerprint


class StrategyRunner:
    def __init__(
        self,
        spec: StrategyExperimentSpec,
        *,
        output_dir: str | Path = "artifacts/strategy",
        run_id: str | None = None,
    ) -> None:
        self.spec = spec
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.run_dir = Path(output_dir) / self.run_id
        self.store_path = self.run_dir / "run.sqlite"
        self.plan = CampaignPlan(spec, self.run_id)
        self.adapter = self.plan.adapter

    def execution_plan(self) -> dict[str, Any]:
        return self.plan.execution_plan()

    # Retain the original hooks for runners specializing collection.
    def _seed_plan(self) -> list[tuple[int, bool, bool]]:
        return self.plan.seed_plan()

    def _model_lineups(self, player_count: int) -> list[tuple[str, dict[int, str]]]:
        return self.plan.model_lineups(player_count)

    def _opening_arms(self, player_count: int, seed: int) -> list[tuple[str, str, tuple[Any, ...]]]:
        return self.plan.opening_arms(player_count, seed)

    def _match_id(
        self,
        player_count: int,
        model_by_seat: dict[int, str],
        profile_name: str,
        seed: int,
        intervention: bool,
        treatment: str | None,
    ) -> str:
        return self.plan.match_id(
            player_count, model_by_seat, profile_name, seed, intervention, treatment
        )

    def run(self, *, resume: bool = False) -> dict[str, Any]:
        exists = self.run_dir.exists()
        if exists and not resume:
            raise FileExistsError(f"strategy run already exists: {self.run_dir}")
        if not exists:
            provenance = _provenance(self.spec)
            self.run_dir.mkdir(parents=True)
            (self.run_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "run_id": self.run_id,
                        "spec": self.spec.to_dict(),
                        "provenance": provenance,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        with StrategyStore(self.store_path, create=not exists) as store:
            if exists:
                run = store.run_payload()

                stored_spec = StrategyExperimentSpec.from_dict(run["spec"])
                if stored_spec != self.spec:
                    raise ValueError("resume specification differs from stored manifest")
                current = _provenance(self.spec)
                for key in (
                    "source_fingerprint",
                    "artifact_versions",
                    "weights_fingerprint",
                    "python",
                    "budget_profiles",
                ):
                    if run["provenance"].get(key) != current.get(key):
                        raise ValueError(f"resume provenance differs: {key}; start a new run")
                if run["status"] in {"complete", "publishing"}:
                    if (self.run_dir / "integrity.json").exists():
                        raise ValueError("completed strategy artifacts are immutable")
                    return recover_publication(store, run)
                if store.rows("SELECT match_id FROM matches WHERE clean=0 AND rewards_json!='{}'"):
                    raise ValueError("Cannot resume unclean attempt; start a new campaign")
                store.migrate()
                store.set_run_status(self.run_id, "running")
            else:
                store.begin_run(self.run_id, self.spec, provenance)
            try:
                for player_count in self.spec.player_counts:
                    for configuration_key, model_by_seat in self._model_lineups(player_count):
                        for profile_name in (self.spec.profile, *self.spec.comparison_profiles):
                            self._run_configuration(
                                store,
                                player_count,
                                configuration_key,
                                model_by_seat,
                                profile_name,
                                self.spec.interventions,
                            )
                analysis = persist_analysis(store, finalize=True)
            except Exception:
                store.finish_run(self.run_id, "failed")
                raise
            publish_run(store, analysis, self.run_id)
        return analysis

    def _run_configuration(
        self,
        store: StrategyStore,
        player_count: int,
        configuration_key: str,
        model_by_seat: dict[int, str],
        profile_name: str,
        interventions: bool,
    ) -> None:
        discovery_stopped = False
        for game_index, (seed, holdout, intervene) in enumerate(self._seed_plan()):
            if discovery_stopped and not holdout:
                continue
            block_key = f"p{player_count}:{configuration_key}:{profile_name}:seed{seed}"
            self._run_one(
                store,
                player_count,
                model_by_seat,
                profile_name,
                seed,
                block_key,
                holdout,
                intervention=False,
                treatment=None,
            )
            if interventions and intervene:
                for treatment, group, actions in self._opening_arms(player_count, seed):
                    self._run_one(
                        store,
                        player_count,
                        model_by_seat,
                        profile_name,
                        seed,
                        f"{block_key}:group:{group}",
                        holdout,
                        intervention=True,
                        treatment=treatment,
                        forced_actions=actions,
                    )
            if self._precision_reached(
                store,
                player_count,
                configuration_key,
                profile_name,
                game_index + 1,
            ):
                discovery_stopped = True

    def _precision_reached(
        self,
        store: StrategyStore,
        player_count: int,
        configuration_key: str,
        profile_name: str,
        completed_games: int,
    ) -> bool:
        target = self.spec.target_ci_half_width
        if target is None or completed_games < self.spec.stopping_min_games:
            return False
        prefix = f"p{player_count}:{configuration_key}:{profile_name}:seed"
        requested = tuple(self.spec.metadata.get("treatments", ()))
        if requested and self.spec.interventions:
            return self._causal_precision_reached(store, prefix, requested, target)
        rows = store.rows(
            "SELECT rewards_json FROM matches WHERE substr(block_key,1,?)=? "
            "AND intervention=0 AND clean=1 AND holdout=0",
            (len(prefix), prefix),
        )
        effects = []
        for row in rows:
            rewards = {int(key): value for key, value in json.loads(row["rewards_json"]).items()}
            opponents = [reward for seat, reward in rewards.items() if seat != 0]
            if opponents:
                effects.append(rewards.get(0, 0.0) - sum(opponents) / len(opponents))
        return self._ci_is_precise(effects, target)

    def _causal_precision_reached(
        self,
        store: StrategyStore,
        prefix: str,
        treatments: tuple[str, ...],
        target: float,
    ) -> bool:
        matches = [
            row
            for row in load_matches(store)
            if row["block_key"].startswith(prefix) and not row["holdout"]
        ]
        maps = strategy_maps(
            matches,
            [],
            effect_unit="win_share",
            planned_treatments=store.run_payload()["provenance"].get("planned_treatments", {}),
        )
        for treatment in treatments:
            rows = [row for row in maps["causal"] if row["map_bin"] == treatment]
            if not rows or any(
                row["sample_size"] < self.spec.stopping_min_games
                or row["ci_low"] is None
                or (row["ci_high"] - row["ci_low"]) / 2 > target
                for row in rows
            ):
                return False
        return True

    def _ci_is_precise(self, effects: list[float], target: float) -> bool:
        if len(effects) < self.spec.stopping_min_games:
            return False
        _effect, low, high = mean_ci(effects)
        return low is not None and high is not None and (high - low) / 2 <= target

    def _run_one(
        self,
        store: StrategyStore,
        player_count: int,
        model_by_seat: dict[int, str],
        profile_name: str,
        seed: int,
        block_key: str,
        holdout: bool,
        *,
        intervention: bool,
        treatment: str | None,
        forced_actions: tuple[Any, ...] = (),
    ) -> None:
        game = make_game(self.spec.game_key, num_players=player_count, seed=seed)
        initial_state = None
        treatment_player = None
        if intervention:
            initial_state = game.initial_state()
            adapter = self.adapter
            rebuilt_actions: list[Any] = []
            for template_action in forced_actions:
                treatment_player = game.current_player(initial_state)
                legal = game.legal_actions(initial_state)
                template_safe = adapter.safe_action(template_action)
                forced_action = next(
                    (action for action in legal if adapter.safe_action(action) == template_safe),
                    None,
                )
                if forced_action is None:
                    raise ValueError(
                        f"cannot rebuild treatment {treatment!r} from action "
                        f"{template_safe!r} at forced ply {len(rebuilt_actions)}"
                    )
                rebuilt_actions.append(forced_action)
                game.apply_action(initial_state, forced_action)
            forced_actions = tuple(rebuilt_actions)

        profile = ALL_PROFILES.get(profile_name)
        if profile is None:
            raise ValueError(f"unknown strategy budget profile: {profile_name}")
        agents = [
            create_agent(
                model_by_seat[seat],
                game=game,
                context="atlas",
                profile=profile,
                seed=seed * 100 + seat,
                label=f"{model_by_seat[seat]}@{profile_name}:seat{seat}",
            )
            for seat in range(player_count)
        ]
        match_id = self._match_id(
            player_count,
            model_by_seat,
            profile_name,
            seed,
            intervention,
            treatment,
        )
        if store.match_is_complete(match_id):
            return
        if store.rows("SELECT match_id FROM matches WHERE match_id=?", (match_id,)):
            store.discard_incomplete_match(match_id)
        store.add_match(
            match_id=match_id,
            run_id=self.run_id,
            game_key=self.spec.game_key,
            player_count=player_count,
            seed=seed,
            block_key=block_key,
            profile=profile_name,
            model_by_seat=model_by_seat,
            holdout=holdout,
            intervention=intervention,
            treatment=treatment,
            treatment_player=treatment_player,
            treatment_action=(
                self.adapter.safe_action(forced_actions[-1]) if forced_actions else None
            ),
            treatment_actions=(
                [self.adapter.safe_action(action) for action in forced_actions]
                if forced_actions
                else None
            ),
        )
        observer = DecisionObserver(
            match_id=match_id,
            store=store,
            adapter=self.adapter,
            model_by_seat=model_by_seat,
        )
        run_match(
            game,
            agents,
            chance_seed=seed,
            determinization_seed=seed,
            strict=True,
            strict_reproducible=True,
            pimc_worlds=self.spec.determinization_worlds,
            max_turns=self.spec.max_turns,
            initial_state=initial_state,
            observer=observer,
        )


__all__ = ["StrategyRunner", "write_run_artifacts"]
