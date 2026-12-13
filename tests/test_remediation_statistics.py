import json

import pytest

from algorithms.evolutionary.genetic import GeneticOptimizer, Individual
from strategy.analysis import _claims, _mark_fdr
from strategy.statistics import (
    cluster_sign_flip_p,
    mean_ci,
    paired_cluster_bootstrap,
    stratified_cluster_contrast,
    stratified_cluster_mean,
)


def test_equal_noisy_models_retain_within_model_uncertainty():
    blocks = {str(index): [float(index % 2)] for index in range(30)}
    one = stratified_cluster_mean({"a": blocks}, samples=300)
    two = stratified_cluster_mean({"a": blocks, "b": blocks}, samples=300)
    assert one == two
    assert two[1] < two[0] < two[2]


def test_duplicating_decisions_does_not_change_clustered_contrast():
    blocks = {
        str(index): [(float(index % 2), True), (float(index % 3 == 0), False)]
        for index in range(30)
    }
    before = stratified_cluster_contrast({"a": blocks}, samples=200)
    duplicated = {key: values * 100 for key, values in blocks.items()}
    assert stratified_cluster_contrast({"a": duplicated}, samples=200) == before


def test_degenerate_and_empty_evidence_cannot_establish_significance():
    assert mean_ci([]) == (None, None, None)
    for value in (-1.0, 0.0, 1.0):
        blocks = {str(index): [value] for index in range(30)}
        assert paired_cluster_bootstrap(blocks)[1:] == (None, None)
        assert cluster_sign_flip_p({"a": blocks}) is None
        row = {"effect": value, "ci_low": None, "ci_high": None}
        _mark_fdr([row])
        assert row["p_value"] is None and not row["significant_fdr"]
        json.dumps(row, allow_nan=False)


def test_confidence_levels_and_invalid_arguments():
    blocks = {str(index): [float(index % 3)] for index in range(30)}
    intervals = [
        paired_cluster_bootstrap(blocks, samples=500, confidence=c) for c in (0.90, 0.95, 0.99)
    ]
    assert intervals[2][1] <= intervals[1][1] <= intervals[0][1]
    assert intervals[2][2] >= intervals[1][2] >= intervals[0][2]
    assert mean_ci([0, 1, 2], 0.99)[2] > mean_ci([0, 1, 2], 0.95)[2]
    for confidence in (0, 1, float("nan")):
        with pytest.raises(ValueError):
            mean_ci([0, 1], confidence)
    with pytest.raises(ValueError):
        paired_cluster_bootstrap(blocks, samples=0)


def test_holdout_cannot_reverse_discovery_direction_or_create_robust_claim():
    instruments = ["alphabeta@tournament", "heuristic@interactive"]
    run = {
        "spec": {
            "game_key": "four_in_a_row",
            "model_keys": ["alphabeta", "heuristic"],
            "profile": "tournament",
            "comparison_profiles": ["interactive"],
        }
    }
    rows = []
    for model in instruments:
        for index in range(40):
            effect = -1 if index < 10 else 1
            rows.append(
                {
                    "player_count": 2,
                    "intervention": False,
                    "clean": True,
                    "holdout": index >= 10,
                    "seed": index,
                    "block_key": str(index),
                    "instruments": {0: model},
                    "rewards": {0: (effect + 1) / 2, 1: (1 - effect) / 2},
                }
            )
    claims = _claims(run, rows, [], {"causal_standardized": []}, {"score": 0})
    assert claims[0].effect == -1
    assert claims[0].status.value != "robust"


def test_sufficient_common_profile_confirmation_can_be_robust():
    instruments = [
        f"{model}@{profile}"
        for model in ("alphabeta", "heuristic")
        for profile in ("tournament", "interactive")
    ]
    run = {
        "spec": {
            "game_key": "four_in_a_row",
            "model_keys": ["alphabeta", "heuristic"],
            "profile": "tournament",
            "comparison_profiles": ["interactive"],
            "stopping_min_games": 30,
        }
    }
    from strategy.types import artifact_versions

    run["confirmation_finalizing"] = True
    run["provenance"] = {"artifact_versions": artifact_versions("four_in_a_row")}
    rows = []
    for instrument in instruments:
        for index in range(80):
            effect = 0.4 if index % 2 else 0.8
            rows.append(
                {
                    "player_count": 2,
                    "intervention": False,
                    "clean": True,
                    "holdout": index >= 40,
                    "seed": index,
                    "block_key": str(index),
                    "instruments": {0: instrument},
                    "rewards": {0: (effect + 1) / 2, 1: (1 - effect) / 2},
                }
            )
    claims = _claims(run, rows, [], {"causal_standardized": []}, {"score": 0})
    assert claims[0].status.value == "robust"
    frozen = claims[0].sensitivity["frozen_claim"]
    changed = [dict(row, rewards={0: 0, 1: 1}) if row["holdout"] else row for row in rows]
    unconfirmed = _claims(run, changed, [], {"causal_standardized": []}, {"score": 0})[0]
    assert unconfirmed.sensitivity["frozen_claim"] == frozen
    assert unconfirmed.effect == claims[0].effect
    assert unconfirmed.status.value != "robust"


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
    monkeypatch.setattr("strategy.runner._source_fingerprint", lambda _: "changed-source")
    with pytest.raises(ValueError, match="source_fingerprint"):
        runner.run(resume=True)


def test_incomplete_or_unclean_intervention_block_is_excluded():
    from strategy.analysis import _strategy_maps

    rows = [
        {
            "player_count": 2,
            "block_key": "p2:seed1:group:opening",
            "seed": 1,
            "intervention": True,
            "clean": True,
            "treatment": name,
            "treatment_player": 0,
            "instruments": {0: "heuristic@tournament"},
            "rewards": {0: value, 1: 1 - value},
        }
        for name, value in (("a", 1), ("b", 0.5), ("c", 0))
    ]
    planned = {"p2:seed1:group:opening": ["a", "b", "c"]}
    assert _strategy_maps(rows, [], effect_unit="win_share", planned_treatments=planned)["causal"]
    assert not _strategy_maps(rows[:2], [], effect_unit="win_share", planned_treatments=planned)[
        "causal"
    ]
    rows[-1]["clean"] = False
    assert not _strategy_maps(rows, [], effect_unit="win_share", planned_treatments=planned)[
        "causal"
    ]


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


class FixedPopulation(GeneticOptimizer):
    def _initialize_population(self):
        return [Individual({"choice": 0}), Individual({"choice": 1})]

    def _next_generation(self, population):
        return population


def batch_fitness(task):
    config, generation = task
    return ((1.0, 0.8), (0.0, 0.9))[generation][config["choice"]]


@pytest.mark.parametrize("workers", [1, 2])
def test_rotating_batch_selects_final_population_winner(workers):
    optimizer = FixedPopulation(
        {},
        lambda _: 0,
        population_size=2,
        generations=2,
        worker_fn=batch_fitness,
        worker_args_factory=int,
        n_workers=workers,
    )
    assert optimizer.run(verbose=False).config["choice"] == 1


def test_causal_counts_and_uncertainty_cluster_shared_seeds_across_lineups():
    from strategy.analysis import _invalid_intervention_pairs, _strategy_maps

    rows = []
    for seed, effect in enumerate((0.1, 0.4, -0.2)):
        for model in ("heuristic@tournament", "alphabeta@tournament"):
            for lineup in range(3):
                for treatment, reward in (("a", 0.5 + effect), ("b", 0.5)):
                    rows.append(
                        {
                            "player_count": 2,
                            "block_key": f"{model}:{lineup}:seed{seed}:group:opening",
                            "seed": seed,
                            "intervention": True,
                            "clean": True,
                            "treatment": treatment,
                            "treatment_player": 0,
                            "instruments": {0: model},
                            "rewards": {0: reward, 1: 1 - reward},
                        }
                    )
    result = _strategy_maps(rows, [], effect_unit="win_share")
    assert all(row["sample_size"] == 3 for row in result["causal"])
    assert all(row["sample_size"] == 3 for row in result["causal_standardized"])
    assert _invalid_intervention_pairs(rows, {}) == set()
    rows[0]["clean"] = False
    assert len(_invalid_intervention_pairs(rows, {})) == 1


def test_numeric_evidence_counts_shared_seeds_and_separates_decision_count():
    from strategy.analysis import _strategy_family_evidence

    rows = []
    for model in ("heuristic@tournament", "alphabeta@tournament"):
        for seed in range(8):
            for _decision in range(4):
                rows.append(
                    {
                        "intervention": False,
                        "instruments": {0: model},
                        "player_id": 0,
                        "player_count": 2,
                        "seed": seed,
                        "rewards": {0: seed % 3 / 2},
                        "action_family": "play",
                        "features": {"mobility": seed},
                    }
                )
    item = _strategy_family_evidence(rows)["numeric_associations"][0]
    assert item["sample_size"] == item["independent_blocks"] == 8
    assert item["decision_count"] == 64
    assert item["p_value"] is None
