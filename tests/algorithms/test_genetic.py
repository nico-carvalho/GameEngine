from algorithms.evolutionary.genetic import GeneticOptimizer, Individual


class TestGenetic:
    def test_basic_optimization(self):
        def fitness(config):
            return -((config["x"] - 3.0) ** 2 + (config["y"] - 5.0) ** 2)

        optimizer = GeneticOptimizer(
            base_config={"x": 0.0, "y": 0.0},
            fitness_fn=fitness,
            population_size=10,
            generations=5,
            seed=42,
        )
        best = optimizer.run(verbose=False)
        assert best.fitness > -100

    def test_individual_mutate(self):
        import random

        ind = Individual(config={"a": 1.0, "b": 2.0})
        ind.mutate(1.0, 0.1, random.Random(42))
        # At least one value should have changed
        assert ind.config["a"] != 1.0 or ind.config["b"] != 2.0
