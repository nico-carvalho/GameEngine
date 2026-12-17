"""Regression coverage from tests/test_remediation_statistics.py at 11ff0c4."""

import pytest

from algorithms.evolutionary.genetic import GeneticOptimizer, Individual


class FixedPopulation(GeneticOptimizer):
    def _initialize_population(self):
        return [Individual({"choice": 0}), Individual({"choice": 1})]

    def _next_generation(self, population):
        return population


def batch_fitness(task):
    config, generation = task
    return ((1.0, 0.8), (0.0, 0.9))[generation][config["choice"]]


@pytest.mark.slow
@pytest.mark.multiprocess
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
