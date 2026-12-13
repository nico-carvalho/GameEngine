"""
Generic genetic algorithm optimizer for tuning agent configurations.

Works with any Game + Agent combination. Evolves a population of
configuration vectors to maximize fitness (typically win rate).

Inspired by the GA tuners in both Schotten Totten and Kingdomino repos,
but generalized to work with any parameterizable agent.
"""

from __future__ import annotations

import copy
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from engine.logging import get_logger

log = get_logger(__name__)


class FitnessResult(Protocol):
    """Structured fitness reports accepted by the optimizer."""

    @property
    def fitness(self) -> float: ...


FitnessValue = float | FitnessResult


@dataclass
class Individual:
    """A single member of the genetic population."""

    config: dict[str, float]
    fitness: float = 0.0
    games_played: int = 0
    wins: int = 0
    report: Any = None

    def mutate(self, mutation_rate: float, mutation_scale: float, rng: random.Random) -> None:
        for key in self.config:
            if rng.random() < mutation_rate:
                delta = rng.gauss(0, mutation_scale)
                self.config[key] = max(0.0, self.config[key] + delta)

    def crossover(self, other: Individual, rng: random.Random) -> Individual:
        child_config = {}
        for key in self.config:
            child_config[key] = self.config[key] if rng.random() < 0.5 else other.config[key]
        return Individual(config=child_config)


class GeneticOptimizer:
    """Genetic algorithm for evolving agent configurations.

    Args:
        population_size: Number of individuals per generation.
        generations: Number of generations to run.
        mutation_rate: Probability of mutating each gene.
        mutation_scale: Standard deviation of mutation perturbation.
        elite_fraction: Fraction of top performers to keep.
        games_per_eval: Number of games per fitness evaluation.
        fitness_fn: Callable(config) -> float or a report with a fitness field.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        base_config: dict[str, float],
        fitness_fn: Callable[[dict[str, float]], FitnessValue],
        population_size: int = 20,
        generations: int = 50,
        mutation_rate: float = 0.3,
        mutation_scale: float = 0.1,
        elite_fraction: float = 0.2,
        seed: int | None = None,
        worker_fn: Callable[[tuple[dict[str, float], Any]], FitnessValue] | None = None,
        worker_args: Any | None = None,
        worker_args_factory: Callable[[int], Any] | None = None,
        n_workers: int = 1,
    ) -> None:
        self.base_config = base_config
        self.fitness_fn = fitness_fn
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale
        self.elite_count = max(1, int(population_size * elite_fraction))
        self._rng = random.Random(seed)
        self.history: list[dict[str, Any]] = []
        # Parallel fitness support. ``worker_fn`` must be a picklable
        # top-level callable taking ``(config_dict, worker_args)`` and
        # returning a fitness float or report. When ``n_workers > 1`` the optimizer
        # evaluates the whole population concurrently via
        # ``ProcessPoolExecutor``.
        self._worker_fn = worker_fn
        self._worker_args = worker_args
        self._worker_args_factory = worker_args_factory
        self._n_workers = max(1, int(n_workers))

    def run(self, verbose: bool = True) -> Individual:
        """Run the genetic algorithm and return the best individual."""
        population = self._initialize_population()

        best_ever: Individual | None = None

        use_parallel = self._n_workers > 1 and self._worker_fn is not None
        executor = None
        if use_parallel:
            from concurrent.futures import ProcessPoolExecutor

            executor = ProcessPoolExecutor(max_workers=self._n_workers)

        try:
            for gen in range(self.generations):
                worker_args = (
                    self._worker_args_factory(gen)
                    if self._worker_args_factory is not None
                    else self._worker_args
                )
                if use_parallel:
                    assert executor is not None and self._worker_fn is not None
                    tasks = [(dict(ind.config), worker_args) for ind in population]
                    results = list(executor.map(self._worker_fn, tasks))
                    for ind, result in zip(population, results, strict=False):
                        ind.report = result
                        ind.fitness = _fitness_value(result)
                elif self._worker_fn is not None:
                    for ind in population:
                        result = self._worker_fn((dict(ind.config), worker_args))
                        ind.report = result
                        ind.fitness = _fitness_value(result)
                else:
                    for ind in population:
                        result = self.fitness_fn(ind.config)
                        ind.report = result
                        ind.fitness = _fitness_value(result)

                population.sort(key=lambda x: x.fitness, reverse=True)

                if (
                    self._worker_args_factory is not None
                    or best_ever is None
                    or population[0].fitness > best_ever.fitness
                ):
                    best_ever = copy.deepcopy(population[0])

                avg_fit = sum(i.fitness for i in population) / len(population)

                if verbose:
                    report_summary = _report_summary(population[0].report)
                    log.info(
                        "Gen %d/%d | Best: %.4f | Avg: %.4f | Selected best: %.4f%s",
                        gen + 1,
                        self.generations,
                        population[0].fitness,
                        avg_fit,
                        best_ever.fitness,
                        report_summary,
                    )

                entry = {
                    "generation": gen + 1,
                    "selection_batch_generation": gen + 1 if self._worker_args_factory else None,
                    "best_fitness": population[0].fitness,
                    "avg_fitness": avg_fit,
                    "best_config": dict(population[0].config),
                }
                best_report = _report_dict(population[0].report)
                if best_report is not None:
                    entry["best_report"] = best_report
                self.history.append(entry)

                population = self._next_generation(population)
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        # ``best_ever`` is set on the first iteration of the loop (which
        # always runs because ``self.generations >= 1`` is expected for any
        # meaningful GA run). The assertion removes the prior
        # ``# type: ignore[return-value]`` (T2 in docs/archive/REFACTOR.md) by making
        # the invariant explicit.
        assert best_ever is not None, (
            "GeneticOptimizer.run produced no best individual — "
            "likely because generations=0. Pass generations>=1."
        )
        return best_ever

    def _initialize_population(self) -> list[Individual]:
        population = [Individual(config=dict(self.base_config))]
        for _ in range(self.population_size - 1):
            config = dict(self.base_config)
            for key in config:
                config[key] = max(0.0, config[key] + self._rng.gauss(0, self.mutation_scale * 2))
            population.append(Individual(config=config))
        return population

    def _next_generation(self, population: list[Individual]) -> list[Individual]:
        elites = [copy.deepcopy(ind) for ind in population[: self.elite_count]]
        children: list[Individual] = []

        while len(elites) + len(children) < self.population_size:
            p1 = self._tournament_select(population)
            p2 = self._tournament_select(population)
            child = p1.crossover(p2, self._rng)
            child.mutate(self.mutation_rate, self.mutation_scale, self._rng)
            children.append(child)

        return elites + children

    def _tournament_select(self, population: list[Individual], k: int = 3) -> Individual:
        candidates = self._rng.sample(population, min(k, len(population)))
        return max(candidates, key=lambda x: x.fitness)

    def save_history(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)


def _fitness_value(result: Any) -> float:
    return float(getattr(result, "fitness", result))


def _report_dict(result: Any) -> dict[str, Any] | None:
    if result is None or not hasattr(result, "to_dict"):
        return None
    return dict(result.to_dict())


def _report_summary(result: Any) -> str:
    if result is None or not hasattr(result, "summary"):
        return ""
    summary = result.summary()
    return f" | {summary}" if summary else ""
