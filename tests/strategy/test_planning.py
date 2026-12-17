from __future__ import annotations

from pathlib import Path

import pytest

from strategy.adapters.registry import strategy_game_keys
from strategy.presets import GLOBAL_PRESETS, atlas_preset, strategy_preset
from strategy.runner import StrategyRunner
from strategy.sharding import plan_parallel_shards
from strategy.types import StrategyExperimentSpec


def test_strategy_games_exclude_solitaire_and_cover_atlas_games():
    assert strategy_game_keys() == (
        "four_in_a_row",
        "schotten_totten",
        "kingdomino",
        "odin",
        "checkers",
    )


def test_four_in_a_row_preset_forbids_standard_mcts():
    assert "mcts" not in GLOBAL_PRESETS["four_in_a_row"].model_keys
    assert "mcts_trunc_8_fast" in GLOBAL_PRESETS["four_in_a_row"].model_keys
    with pytest.raises(ValueError, match="forbids standard MCTS"):
        StrategyExperimentSpec("four_in_a_row", (2,), ("mcts",))
    with pytest.raises(ValueError, match="forbids standard MCTS"):
        StrategyExperimentSpec("FOUR_IN_A_ROW", (2,), ("MCTS",))
    atlas = atlas_preset("four_in_a_row")
    assert atlas.model_keys == ("mcts_trunc_8_fast",)
    assert atlas.comparison_profiles == ()
    assert atlas.games_per_configuration == 50
    assert atlas.metadata["target_paired_blocks"] == 25
    assert atlas.metadata["intervention_blocks"] == 25
    assert atlas.metadata["max_intervention_arms"] == 12
    plan = StrategyRunner(atlas).execution_plan()
    assert plan["standard_mcts_forbidden"] is True
    assert plan["requires_streaming_or_sharding"] is False
    assert plan["estimated_total_matches"] <= 500
    assert plan["player_counts"][0]["minimum_treatment_blocks_by_model"]["mcts_trunc_8_fast"] >= 25


def test_heuristic_pilot_atlas_stays_within_a_few_thousand_matches():
    plans = [StrategyRunner(atlas_preset(game_key)).execution_plan() for game_key in GLOBAL_PRESETS]
    assert plans[0]["models"] == ["mcts_trunc_8_fast"]
    assert all(plan["models"] == ["heuristic"] for plan in plans[1:])
    assert sum(plan["estimated_total_matches"] for plan in plans) <= 5_000


def test_parallel_shards_preserve_exact_budget_and_unique_seed_ranges():
    spec = StrategyExperimentSpec("kingdomino", (2, 3, 4), ("heuristic",))
    shards = plan_parallel_shards(
        spec,
        total_games=1_000,
        run_id="kingdomino-1000",
        shards_per_player_count=4,
        intervention_arms=4,
    )
    assert len(shards) == 12
    assert sum(shard.expected_matches for shard in shards) == 1_000
    assert {shard.intervention_arms for shard in shards} == {3, 4}
    for player_count in spec.player_counts:
        seeds = [shard.spec.seed for shard in shards if shard.spec.player_counts == (player_count,)]
        assert len(seeds) == len(set(seeds))


def test_intervention_arm_limit_never_leaves_singleton_comparison_group():
    spec = StrategyExperimentSpec(
        "kingdomino",
        (3,),
        ("heuristic",),
        metadata={"max_intervention_arms": 4},
    )
    arms = StrategyRunner(spec)._opening_arms(3, 42)
    group_counts = {}
    for _treatment, group, _actions in arms:
        group_counts[group] = group_counts.get(group, 0) + 1
    assert len(arms) == 3
    assert all(count >= 2 for count in group_counts.values())


def test_strategy_spec_rejects_ambiguous_or_empty_campaign_dimensions():
    with pytest.raises(ValueError, match="player_counts must be unique"):
        StrategyExperimentSpec("checkers", (2, 2), ("random",))
    with pytest.raises(ValueError, match="model_keys must be unique"):
        StrategyExperimentSpec("checkers", (2,), ("RANDOM", "random"))
    with pytest.raises(ValueError, match="budget profiles must be unique"):
        StrategyExperimentSpec(
            "checkers",
            (2,),
            ("random",),
            profile="TOURNAMENT",
            comparison_profiles=("tournament",),
        )
    with pytest.raises(ValueError, match="games_per_configuration"):
        strategy_preset("checkers", games=0)


def test_model_rotation_places_every_model_in_every_seat(tmp_path: Path):
    spec = StrategyExperimentSpec("four_in_a_row", (2,), ("alphabeta", "heuristic", "random"))
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="rotations")
    mixed = [lineup for name, lineup in runner._model_lineups(2) if name.startswith("mixed")]
    for seat in range(2):
        assert {lineup[seat] for lineup in mixed} == set(spec.model_keys)
