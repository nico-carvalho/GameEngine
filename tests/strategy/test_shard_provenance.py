"""Regression coverage from tests/test_remediation_statistics.py at 11ff0c4."""

import pytest


def test_shards_preserve_all_model_lineups_and_profiles():
    from strategy.runner import StrategyRunner
    from strategy.sharding import plan_parallel_shards
    from strategy.types import StrategyExperimentSpec

    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random", "heuristic"),
        comparison_profiles=("interactive",),
        interventions=False,
    )
    shards = plan_parallel_shards(
        spec, total_games=32, run_id="coverage", shards_per_player_count=2
    )
    assert sum(shard.expected_matches for shard in shards) == 32
    assert all(shard.spec.comparison_profiles == ("interactive",) for shard in shards)
    assert all(
        StrategyRunner(shard.spec).execution_plan()["player_counts"][0]["lineups"] == 4
        for shard in shards
    )
    with pytest.raises(ValueError, match="divisible"):
        plan_parallel_shards(spec, total_games=31, run_id="bad-budget")


def test_resume_rejects_changed_source_provenance(tmp_path, monkeypatch):
    from strategy.runner import StrategyRunner
    from strategy.store import StrategyStore
    from strategy.types import StrategyExperimentSpec

    spec = StrategyExperimentSpec(
        "four_in_a_row", (2,), ("random",), games_per_configuration=2, interventions=False
    )
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="provenance")
    runner.run()
    with StrategyStore(runner.store_path) as store:
        store.set_run_status("provenance", "failed")
    monkeypatch.setattr("strategy.provenance.source_fingerprint", lambda _: "changed-source")
    with pytest.raises(ValueError, match="source_fingerprint"):
        runner.run(resume=True)


def test_serial_and_shard_seed_membership_agrees_and_interventions_cover_holdout():
    from strategy.runner import StrategyRunner, _is_holdout
    from strategy.sharding import plan_parallel_shards
    from strategy.types import StrategyExperimentSpec

    spec = StrategyExperimentSpec("four_in_a_row", (2,), ("random",), games_per_configuration=100)
    serial = StrategyRunner(spec)._seed_plan()
    assert any(holdout and intervene for _seed, holdout, intervene in serial)
    shards = plan_parallel_shards(
        spec, total_games=120, run_id="partitions", shards_per_player_count=2
    )
    shard_blocks = [block for shard in shards for block in StrategyRunner(shard.spec)._seed_plan()]
    assert any(holdout and intervene for _seed, holdout, intervene in shard_blocks)
    for seed, holdout, _intervene in shard_blocks:
        assert holdout == _is_holdout(seed, spec.holdout_fraction)
    assert len({seed for seed, _, _ in shard_blocks}) == len(shard_blocks)
