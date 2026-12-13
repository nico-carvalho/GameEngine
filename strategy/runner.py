"""Reproducible observational and opening-intervention strategy runner."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agents.defaults import (
    ALL_PROFILES,
    create_agent,
    load_best_heuristic_weights,
    load_tuned_heuristic_weights,
)
from engine.game import Game
from experiments.match_runner import run_match
from games.registry import make_game
from strategy.adapters.base import StrategyGameAdapter
from strategy.adapters.registry import get_strategy_adapter
from strategy.analysis import _load_matches, _strategy_maps, persist_analysis
from strategy.observer import DecisionObserver
from strategy.statistics import (
    DEFAULT_BOOTSTRAP_SAMPLES,
    DEFAULT_CONFIDENCE,
    INITIATIVE_BOOTSTRAP_SAMPLES,
    PRACTICAL_EFFECT_WIN_SHARE,
    SIGN_FLIP_SAMPLES,
    STATISTICS_SEED,
    mean_ci,
)
from strategy.store import SCHEMA_VERSION, StrategyStore
from strategy.types import StrategyExperimentSpec, artifact_versions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MONOLITHIC_ANALYSIS_MATCH_LIMIT = 50_000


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
        self.adapter = get_strategy_adapter(spec.game_key)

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
                    return _recover_publication(store, run)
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

    def execution_plan(self) -> dict[str, Any]:
        profiles = (self.spec.profile, *self.spec.comparison_profiles)
        player_plans = []
        total_matches = 0
        for player_count in self.spec.player_counts:
            lineups = self._model_lineups(player_count)
            planned_arms = [
                self._opening_arms(player_count, seed)
                for seed, _held_out, intervene in self._seed_plan()
                if intervene
            ]
            blocks = len(planned_arms)
            arms = [arm for group in planned_arms for arm in group]
            configurations = len(lineups) * len(profiles)
            observational = configurations * self.spec.games_per_configuration
            intervention_matches = configurations * len(arms)
            treatment_counts: dict[str, dict[str, int]] = {
                model: {} for model in self.spec.model_keys
            }
            for treatment, _group, actions in arms:
                actor_seat = len(actions) - 1
                for model in self.spec.model_keys:
                    occurrences = sum(lineup.get(actor_seat) == model for _name, lineup in lineups)
                    treatment_counts[model][treatment] = treatment_counts[model].get(
                        treatment, 0
                    ) + occurrences * len(profiles)
            total_matches += observational + intervention_matches
            player_plans.append(
                {
                    "player_count": player_count,
                    "lineups": len(lineups),
                    "profiles": list(profiles),
                    "games_per_configuration": self.spec.games_per_configuration,
                    "intervention_blocks": blocks,
                    "treatments": len({treatment for treatment, _group, _actions in arms}),
                    "observational_matches": observational,
                    "intervention_matches": intervention_matches,
                    "minimum_treatment_blocks_by_model": {
                        model: min(counts.values()) if counts else 0
                        for model, counts in treatment_counts.items()
                    },
                }
            )
        return {
            "game_key": self.spec.game_key,
            "models": list(self.spec.model_keys),
            "player_counts": player_plans,
            "estimated_total_matches": total_matches,
            "aggregation_mode": "in_memory_event_scan",
            "requires_streaming_or_sharding": (total_matches > MONOLITHIC_ANALYSIS_MATCH_LIMIT),
            "standard_mcts_forbidden": self.spec.game_key == "four_in_a_row",
        }

    def _seed_plan(self) -> list[tuple[int, bool, bool]]:
        if "seed_blocks" in self.spec.metadata:
            blocks = self.spec.metadata["seed_blocks"]
            if len(blocks) != self.spec.games_per_configuration or len(
                {b["seed"] for b in blocks}
            ) != len(blocks):
                raise ValueError("Invalid stored seed schedule")
            if any(
                b["holdout"] != _is_holdout(b["seed"], self.spec.holdout_fraction) for b in blocks
            ):
                raise ValueError("Stored holdout schedule differs from seed partition")
            return [(b["seed"], b["holdout"], b["intervention"]) for b in blocks]
        total = self.spec.games_per_configuration
        intervention_blocks = min(
            total, int(self.spec.metadata.get("intervention_blocks", max(2, total // 5)))
        )
        if intervention_blocks < 0:
            raise ValueError("intervention_blocks must be nonnegative")
        holdout_indices = {
            index
            for index in range(total)
            if _is_holdout(self.spec.seed + index, self.spec.holdout_fraction)
        }
        discovery_indices = set(range(total)) - holdout_indices
        holdout_count = round(intervention_blocks * self.spec.holdout_fraction)
        if intervention_blocks >= 2 and holdout_indices and discovery_indices:
            holdout_count = max(1, min(intervention_blocks - 1, holdout_count))
        intervention_indices = set(sorted(holdout_indices)[:holdout_count])
        intervention_indices.update(
            sorted(discovery_indices)[: intervention_blocks - len(intervention_indices)]
        )
        if len(intervention_indices) < intervention_blocks:
            intervention_indices.update(
                sorted(set(range(total)) - intervention_indices)[
                    : intervention_blocks - len(intervention_indices)
                ]
            )
        return [
            (
                self.spec.seed + index,
                index in holdout_indices,
                self.spec.interventions and index in intervention_indices,
            )
            for index in range(total)
        ]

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

    def _model_lineups(self, player_count: int) -> list[tuple[str, dict[int, str]]]:
        lineups: list[tuple[str, dict[int, str]]] = []
        seen: set[tuple[str, ...]] = set()

        def add(name: str, models: tuple[str, ...]) -> None:
            if models in seen:
                return
            seen.add(models)
            lineups.append((name, dict(enumerate(models))))

        for model in self.spec.model_keys:
            add(f"self:{model}", (model,) * player_count)
        if self.spec.rotate_seats and len(self.spec.model_keys) > 1:
            model_count = len(self.spec.model_keys)
            for shift in range(model_count):
                models = tuple(
                    self.spec.model_keys[(seat + shift) % model_count]
                    for seat in range(player_count)
                )
                add(f"mixed:{shift}", models)
        return lineups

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
            for row in _load_matches(store)
            if row["block_key"].startswith(prefix) and not row["holdout"]
        ]
        maps = _strategy_maps(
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

    def _opening_arms(self, player_count: int, seed: int) -> list[tuple[str, str, tuple[Any, ...]]]:
        game = make_game(self.spec.game_key, num_players=player_count, seed=seed)
        state = game.initial_state()
        frozen = self.spec.metadata.get("planned_opening_arms")
        if frozen is not None:
            result = []
            for arm in frozen.get(str(seed), []):
                current = game.clone_state(state)
                actions = []
                for raw in arm["actions"]:
                    action = next(
                        (
                            a
                            for a in game.legal_actions(current)
                            if self.adapter.safe_action(a) == raw
                        ),
                        None,
                    )
                    if action is None:
                        raise ValueError("Stored opening arm is incompatible with current rules")
                    actions.append(action)
                    game.apply_action(current, action)
                result.append((arm["treatment"], arm["group"], tuple(actions)))
            return result
        if game.is_chance_node(state) or game.is_terminal(state):
            return []
        actor = game.current_player(state)
        adapter = self.adapter
        map_representatives: dict[str, Any] = {}
        strategy_representatives: dict[tuple[str, str], Any] = {}
        for action in game.legal_actions(state):
            labels = _treatment_labels(adapter, game, state, actor, action)
            map_representatives.setdefault(labels[0], action)
            for label in labels[1:]:
                group = label.split(":", 1)[0]
                strategy_representatives.setdefault((group, label), action)
        ordered: list[tuple[str, str, tuple[Any, ...]]] = [
            (treatment, "opening_map", (action,))
            for treatment, action in sorted(map_representatives.items())
        ] + [
            (treatment, f"opening_{group}", (action,))
            for (group, treatment), action in sorted(strategy_representatives.items())
        ]
        if self.spec.game_key == "four_in_a_row":
            for opening, first_action in sorted(map_representatives.items()):
                response_state = game.initial_state()
                game.apply_action(response_state, first_action)
                from strategy.adapters.four_in_a_row import response_label

                responses: dict[str, Any] = {}
                for response in game.legal_actions(response_state):
                    response_bin = response_label(first_action, response, response_state.cols)
                    responses.setdefault(response_bin, response)
                ordered.extend(
                    (
                        response_bin,
                        f"response:{opening}",
                        (first_action, response),
                    )
                    for response_bin, response in sorted(responses.items())
                )
        default_max_arms = 40 if self.spec.game_key == "four_in_a_row" else 16
        max_arms = int(self.spec.metadata.get("max_intervention_arms", default_max_arms))
        comparisons = self.spec.metadata.get("comparison_groups")
        if comparisons is not None:
            # Confirmation compares against the exact source alternatives, even
            # when dropping unrelated groups frees space under the arm cap.
            groups = comparisons.get(str(player_count), {})
            selected: list[tuple[str, str, tuple[Any, ...]]] = []
            for group, labels in groups.items():
                actions_by_label = {
                    label: actions for label, key, actions in ordered if key == group
                }
                if all(label in actions_by_label for label in labels):
                    selected.extend((label, group, actions_by_label[label]) for label in labels)
            if len(selected) > max_arms:
                raise ValueError("Frozen comparison groups exceed arm cap")
            return selected
        requested = set(self.spec.metadata.get("treatments", ()))
        if requested:
            requested_groups = {
                group for treatment, group, _actions in ordered if treatment in requested
            }
            ordered = [arm for arm in ordered if arm[1] in requested_groups]
        return _select_grouped_arms(ordered, max_arms)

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

    def _match_id(
        self,
        player_count: int,
        model_by_seat: dict[int, str],
        profile_name: str,
        seed: int,
        intervention: bool,
        treatment: str | None,
    ) -> str:
        logical_key = json.dumps(
            [
                self.run_id,
                self.spec.game_key,
                player_count,
                sorted(model_by_seat.items()),
                profile_name,
                seed,
                intervention,
                treatment,
            ],
            separators=(",", ":"),
        )
        return hashlib.sha256(logical_key.encode("utf-8")).hexdigest()[:16]


def _treatment_labels(
    adapter: StrategyGameAdapter, game: Game, state: Any, actor: int, action: Any
) -> list[str]:
    features = adapter.action_features(game, state, actor, action)
    labels = [adapter.action_bin(game, state, actor, action)]
    family = str(features.get("family", "other"))
    labels.append(f"family:{family}")
    formation = features.get("formation_target")
    if formation is not None:
        labels.append(f"formation:{formation}")
    return list(dict.fromkeys(labels))


def freeze_comparisons(
    planned: dict[str, list[str]], directions: dict[str, int]
) -> dict[str, dict[str, list[str]]]:
    """Require one identifiable control set per selected treatment and player count."""
    comparisons: dict[str, dict[str, list[str]]] = {}
    found = set()
    for key, labels in planned.items():
        players = key.split(":", 1)[0][1:]
        group = key.split(":group:", 1)[1]
        keys = {f"{players}:{label}" for label in labels} & directions.keys()
        if not keys:
            continue
        found.update(keys)
        previous = comparisons.setdefault(players, {}).setdefault(group, labels)
        if len(set(labels)) < 2 or previous != labels:
            raise ValueError("Source comparison group varies across seeds")
    if found != directions.keys():
        raise ValueError("Missing source comparison group")
    return comparisons


def _select_grouped_arms(
    ordered: list[tuple[str, str, tuple[Any, ...]]],
    max_arms: int,
) -> list[tuple[str, str, tuple[Any, ...]]]:
    """Bound treatments without leaving an unpaired singleton comparison group."""
    if max_arms < 2:
        return []
    by_group: dict[str, list[tuple[str, str, tuple[Any, ...]]]] = {}
    group_order: list[str] = []
    for arm in ordered:
        group = arm[1]
        if group not in by_group:
            by_group[group] = []
            group_order.append(group)
        by_group[group].append(arm)

    selected: list[tuple[str, str, tuple[Any, ...]]] = []
    remaining = max_arms
    for group in group_order:
        if remaining < 2:
            break
        candidates = by_group[group]
        take = min(len(candidates), remaining)
        if take < 2:
            continue
        selected.extend(candidates[:take])
        remaining -= take
    return selected


def _is_holdout(seed: int, fraction: float) -> bool:
    # Membership depends on the seed, never the shard or how early discovery stops.
    bucket = int.from_bytes(hashlib.sha256(f"holdout.v2:{seed}".encode()).digest()[:8], "big")
    return bucket < fraction * 2**64


def _resolved_weights(spec: StrategyExperimentSpec) -> dict[str, Any]:
    game = make_game(spec.game_key, num_players=spec.player_counts[0], seed=spec.seed)
    return {
        "promoted": load_best_heuristic_weights(game),
        "tuned": load_tuned_heuristic_weights(game),
    }


def _provenance(spec: StrategyExperimentSpec) -> dict[str, Any]:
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
    schedule = StrategyRunner(spec)._seed_plan()
    planned_treatments: dict[str, list[str]] = {}
    planner = StrategyRunner(spec)
    for players in spec.player_counts:
        for seed, _held_out, intervene in schedule:
            if intervene:
                for treatment, group, _actions in planner._opening_arms(players, seed):
                    planned_treatments.setdefault(
                        f"p{players}:seed{seed}:group:{group}", []
                    ).append(treatment)
    from strategy.analysis import _planned_treatment_family

    family = _planned_treatment_family(planned_treatments)
    models = set(spec.model_keys) - {"random"}
    from strategy.analysis import _confirmation_limits

    # Resolve the real factories. IS-PUCT caps can make different requested
    # profiles identical, while plain heuristics have no search budget.
    game = make_game(spec.game_key, num_players=spec.player_counts[0], seed=spec.seed)
    budgets = {}
    for name in profiles:
        if name not in ALL_PROFILES:
            raise ValueError(f"unknown strategy budget profile: {name}")
        resolved = {}
        for model in sorted(models):
            agent = create_agent(model, game=game, profile=ALL_PROFILES[name], seed=spec.seed)
            resolved[model] = {
                attr: getattr(agent, attr)
                for attr in ("iterations", "depth", "time_limit_sec", "num_worlds")
                if hasattr(agent, attr)
            }
        budgets[name] = resolved
    distinct = len({json.dumps(value, sort_keys=True) for value in budgets.values()}) >= 2
    limits = _confirmation_limits(len(models) * len(profiles), len(family), len(spec.player_counts))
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
        "source_fingerprint": _source_fingerprint(spec.game_key),
        "artifact_versions": artifact_versions(spec.game_key),
        "weights_fingerprint": hashlib.sha256(
            json.dumps(weights, sort_keys=True).encode()
        ).hexdigest(),
        "resolved_weights": weights,
        "evidence_policy": {
            "distinct_budgets": distinct,
            "effective_budgets": budgets,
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
                for profile in profiles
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


def _source_fingerprint(game_key: str) -> str:
    digest = hashlib.sha256()
    roots = [
        PROJECT_ROOT / "strategy",
        PROJECT_ROOT / "engine",
        PROJECT_ROOT / "agents",
        PROJECT_ROOT / "algorithms",
        PROJECT_ROOT / "games" / game_key,
        PROJECT_ROOT / "experiments" / "match_runner.py",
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


def _atomic_export(path: Path, text: str) -> None:
    import tempfile

    fd, filename = tempfile.mkstemp(dir=path.parent)
    temp = Path(filename)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _recover_publication(store: StrategyStore, run: dict[str, Any]) -> dict[str, Any]:
    from strategy.analysis import _validate_collection
    from strategy.replay import replay_match

    path = store.path
    marker = path.parent / ".publishing"
    if run["status"] == "complete" and (
        not marker.exists() or marker.read_text() != store.snapshot_hash()
    ):
        raise ValueError("immutable database lacks matching publication snapshot")
    manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
    if any(manifest[key] != run[key] for key in ("run_id", "spec", "provenance")):
        raise ValueError("publication manifest differs from frozen database")
    _validate_collection(store)
    for row in store.rows("SELECT match_id FROM matches"):
        if not replay_match(store, row["match_id"]).verified:
            raise ValueError("publication replay failed")
    analysis = {
        row["section"]: json.loads(row["payload_json"])
        for row in store.rows("SELECT * FROM aggregates WHERE section != '_pending_sha256'")
    }
    if not analysis.get("finalization", {}).get("complete"):
        raise ValueError("missing finalized aggregates")
    if run["status"] == "publishing":
        publish_run(store, analysis, run["run_id"])
    else:
        analysis["run"] = run
        write_run_artifacts(path, analysis, run["run_id"])
    return analysis


def publish_run(store: StrategyStore, analysis: dict[str, Any], run_id: str) -> None:
    """Commit completion only once the final page image has a durable recovery seal."""
    marker = store.path.parent / ".publishing"
    db = store.connection
    with db:
        store.complete_publication(run_id)
        digest = store.snapshot_hash()
        if marker.exists():
            if marker.read_text() != digest:
                raise ValueError("publication snapshot differs from pending database")
        else:
            try:
                _atomic_export(marker, digest)
            except OSError:
                # A failed acknowledgement after the atomic rename still left a valid seal.
                if marker.exists() and marker.read_text() == digest:
                    db.commit()
                raise
    analysis["run"] = store.run_payload()
    write_run_artifacts(store.path, analysis, run_id)


def write_run_artifacts(store_path: str | Path, analysis: dict[str, Any], run_id: str) -> None:
    path = Path(store_path)
    root = path.parent
    _atomic_export(root / "analysis.json", json.dumps(analysis, indent=2))
    _atomic_export(root / "summary.md", _render_executive_summary(analysis))
    files = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("manifest.json", "analysis.json", "summary.md")
    }
    files["run.sqlite"] = (root / ".publishing").read_text()
    _atomic_export(
        root / "integrity.json",
        json.dumps(
            {"run_id": run_id, "run_sqlite_sha256": files["run.sqlite"], "files": files}, indent=2
        ),
    )
    (root / ".publishing").unlink(missing_ok=True)


def _render_executive_summary(analysis: dict[str, Any]) -> str:
    report = analysis["executive_summary"]
    outcome = report["primary_outcome"]
    lines = [
        f"# {report['title']}",
        "",
        f"**Evidence status:** {report['readiness']}",
        "",
        (
            "**Bottom line:** At least one claim passed all confirmation checks."
            if report["readiness"] == "confirmatory"
            else "**Bottom line:** This run can generate hypotheses, but it does not establish "
            "a general strategy recommendation."
        ),
        "",
        "## What was run",
        "",
        report["scope"],
        "",
        "## What the numbers mean",
        "",
        f"Primary outcome: **{outcome['label']}**. {outcome['interpretation']}",
        "",
        "A difference of +10 percentage points means, for example, moving from 40% to 50% "
        "average win share. Forced-opening effects compare one opening with the average of "
        "the other openings under the same seed, deal, lineup, and continuation policy.",
        "",
        "Confidence intervals measure variation across the tested seed/deal blocks. They do "
        "not remove policy bias or prove that the result applies to stronger agents.",
        "",
        "## Seat / initiative",
        "",
    ]
    for finding in report["initiative_findings"]:
        evidence = (
            "paired observational comparison; seats were not randomly assigned"
            if finding["evidence_kind"] == "paired_observed"
            else finding["evidence_kind"].replace("_", " ")
        )
        lines.append(
            f"- {finding['player_count']} players: {finding['statement']} "
            f"(estimated difference {_signed_percent(finding['estimate'])}; 95% CI "
            f"[{_signed_percent(finding['ci_low'])}, "
            f"{_signed_percent(finding['ci_high'])}]; "
            f"n={finding['sample_size']} player outcomes; {evidence})."
        )
    if not report["initiative_findings"]:
        lines.append("- No seat estimate was available.")

    lines.extend(["", "## Forced-opening comparisons", ""])
    for finding in report["opening_findings"]:
        treated = finding.get("treatment_avg_win_share")
        control = finding.get("control_avg_win_share")
        absolute = (
            f" Treated win share: {_percent(treated)}; comparison win share: {_percent(control)}."
            if treated is not None and control is not None
            else ""
        )
        lines.append(
            f"- {finding['player_count']} players - {finding['treatment_label']}: "
            f"{_signed_percent(finding['estimate'])} versus the other openings "
            f"(95% CI [{_signed_percent(finding['ci_low'])}, "
            f"{_signed_percent(finding['ci_high'])}]; "
            f"n={finding['sample_size']} paired seed/deal blocks).{absolute} "
            f"Interpretation: {_plain_status(finding['status'])}"
        )
    if not report["opening_findings"]:
        lines.append("- No paired opening estimate was available.")

    lines.extend(["", "## Model-bias check", ""])
    if report["model_bias"]["available"]:
        lines.append(f"- Bias score: {report['model_bias']['score']:.3f}.")
    else:
        lines.append(f"- Not available: {report['model_bias']['reason']}")

    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {limitation}" for limitation in report["limitations"])
    if not report["limitations"]:
        lines.append("- No automatic limitation was triggered.")
    lines.extend(["", "## Recommended next step", "", report["next_action"], ""])
    return "\n".join(lines)


def _percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _signed_percent(value: float | None) -> str:
    if value is None:
        return "not estimable"
    return f"{100.0 * value:+.1f} percentage points"


def _plain_status(status: str) -> str:
    return {
        "robust": "confirmatory under the configured checks.",
        "model_sensitive": "model-sensitive; tested policies disagree.",
        "evidence_conflict": (
            "conflicting evidence; observational and forced-opening estimates point "
            "in different directions."
        ),
        "correlational": "correlational only; no forced-opening comparison.",
        "rejected": "not supported by the configured checks.",
        "exploratory": "exploratory; it has not been replicated across policies and budgets.",
    }.get(status, f"{status.replace('_', ' ')}.")


__all__ = ["StrategyRunner", "write_run_artifacts"]
