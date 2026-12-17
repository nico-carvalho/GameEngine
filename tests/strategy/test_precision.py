from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from strategy.runner import StrategyRunner
from strategy.store import StrategyStore
from strategy.types import StrategyExperimentSpec
from tests.support.strategy import _new_store


@pytest.mark.slow
def test_precision_stopping_respects_minimum_games(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=10,
        interventions=False,
        stopping_min_games=2,
        target_ci_half_width=100.0,
    )
    payload = StrategyRunner(spec, output_dir=tmp_path, run_id="early-stop").run()
    from strategy.runner import _is_holdout

    with StrategyStore(tmp_path / "early-stop" / "run.sqlite") as store:
        rows = store.rows("SELECT seed,holdout FROM matches")
    assert {row["seed"] for row in rows if row["holdout"]} == {
        spec.seed + index
        for index in range(10)
        if _is_holdout(spec.seed + index, spec.holdout_fraction)
    }
    assert sum(not row["holdout"] for row in rows) >= spec.stopping_min_games
    assert payload["summary"]["matches"] < 10


def test_precision_stopping_uses_exact_configuration_prefix(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        interventions=False,
        stopping_min_games=2,
        target_ci_half_width=100.0,
    )
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="prefix")
    with _new_store(tmp_path / "prefix.sqlite", spec) as store:
        for index, configuration in enumerate(("self_random", "selfXrandom")):
            match_id = f"match-{index}"
            store.add_match(
                match_id=match_id,
                run_id="test-run",
                game_key="four_in_a_row",
                player_count=2,
                seed=index,
                block_key=f"p2:{configuration}:tournament:seed{index}",
                model_by_seat={0: "random", 1: "random"},
                holdout=False,
            )
            store.complete_match(
                match_id,
                SimpleNamespace(
                    winner=0,
                    rewards={0: 1.0, 1: -1.0},
                    num_turns=1,
                    terminated_cleanly=True,
                ),
            )
        assert not runner._precision_reached(store, 2, "self_random", "tournament", 2)


def test_causal_precision_stopping_uses_paired_treatment_effects(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        stopping_min_games=2,
        target_ci_half_width=0.01,
        metadata={"treatments": ["column:3"]},
    )
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="causal-stop")
    with _new_store(tmp_path / "causal.sqlite", spec) as store:
        for block in range(2):
            for treatment, reward in (("column:3", 1.0), ("column:2", 0.0)):
                match_id = f"match-{block}-{treatment}"
                store.add_match(
                    match_id=match_id,
                    run_id="test-run",
                    game_key="four_in_a_row",
                    player_count=2,
                    seed=block,
                    block_key=f"p2:self:random:tournament:seed{block}:group:opening_map",
                    model_by_seat={0: "random", 1: "random"},
                    holdout=False,
                    intervention=True,
                    treatment=treatment,
                    treatment_player=0,
                )
                store.complete_match(
                    match_id,
                    SimpleNamespace(
                        winner=0 if reward else 1,
                        rewards={0: reward, 1: 1.0 - reward},
                        num_turns=1,
                        terminated_cleanly=True,
                    ),
                )
        assert not runner._precision_reached(store, 2, "self:random", "tournament", 2)
