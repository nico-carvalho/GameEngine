from __future__ import annotations

from pathlib import Path

import pytest

from strategy.runner import StrategyRunner
from strategy.service import StrategyCatalog
from strategy.sharding import merge_strategy_shards
from strategy.types import StrategyExperimentSpec


@pytest.mark.slow
def test_completed_strategy_shards_merge_into_one_replayable_run(tmp_path: Path):
    source_root = tmp_path / "sources"
    shard_paths = []
    for index, seed in enumerate((101, 202), start=1):
        shard_spec = StrategyExperimentSpec(
            "four_in_a_row",
            (2,),
            ("random",),
            games_per_configuration=1,
            seed=seed,
            interventions=False,
        )
        runner = StrategyRunner(
            shard_spec,
            output_dir=source_root,
            run_id=f"shard-{index}",
        )
        runner.run()
        shard_paths.append(runner.store_path)

    merged_spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=2,
        interventions=False,
        metadata={"sampling_plan": "parallel_merged_campaign"},
    )
    destination = tmp_path / "merged"
    payload = merge_strategy_shards(
        merged_spec,
        shard_paths,
        destination=destination,
        run_id="merged-run",
    )

    assert payload["summary"]["matches"] == 2
    assert payload["run"]["status"] == "complete"
    verification = StrategyCatalog(tmp_path).verify_run("merged")
    assert verification["verified"] is True
    assert verification["replayed_matches"] == 2
