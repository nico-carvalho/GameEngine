"""Deterministic campaign lineups, blocks, treatments and identifiers."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from games.registry import make_game
from strategy.adapters.registry import get_strategy_adapter
from strategy.types import StrategyExperimentSpec

MONOLITHIC_ANALYSIS_MATCH_LIMIT = 50_000


class CampaignPlan:
    def __init__(self, spec: StrategyExperimentSpec, run_id: str = "") -> None:
        self.spec = spec
        self.run_id = run_id
        self.adapter = get_strategy_adapter(spec.game_key)

    def execution_plan(self) -> dict[str, Any]:
        profiles = (self.spec.profile, *self.spec.comparison_profiles)
        player_plans = []
        total_matches = 0
        for player_count in self.spec.player_counts:
            lineups = self.model_lineups(player_count)
            planned_arms = [
                self.opening_arms(player_count, seed)
                for seed, _held_out, intervene in self.seed_plan()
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

    def seed_plan(self) -> list[tuple[int, bool, bool]]:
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

    def model_lineups(self, player_count: int) -> list[tuple[str, dict[int, str]]]:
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

    def opening_arms(self, player_count: int, seed: int) -> list[tuple[str, str, tuple[Any, ...]]]:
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
            labels = adapter.treatment_labels(game, state, actor, action)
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
        ordered.extend(adapter.response_arms(game, map_representatives))
        default_max_arms = adapter.default_max_arms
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

    def match_id(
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
