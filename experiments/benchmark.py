"""
Benchmarking tools for measuring agent performance.

Collects metrics: win rate, average score, decision time, simulations.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from engine.game import Game
from engine.seeds import derive_seed, resolve_seed
from experiments.match_metrics import MatchMetrics
from experiments.match_runner import budget_summary, run_match
from experiments.parallel import match_agents


@dataclass
class AgentMetrics(MatchMetrics):
    """Performance metrics for a single agent."""

    pass


class Benchmark:
    """Run benchmark matches and collect detailed metrics.

    Args:
        game: Game to benchmark on.
        agents: Dict of label -> agent.
        num_games: Total games to run.
    """

    def __init__(
        self,
        game: Game,
        agents: dict[str, Any],
        num_games: int = 100,
        verbose: bool = True,
        *,
        seed: int | None = 0,
        strict: bool = True,
        strict_reproducible: bool = True,
        pimc_worlds: int | None = None,
        max_turns: int = 10_000,
        agent_factories: dict[str, Callable[..., Any]] | None = None,
        game_factory: Callable[[int], Game] | None = None,
    ) -> None:
        self.game = game
        self.agents = agents
        self.num_games = num_games
        self.verbose = verbose
        self.seed = resolve_seed(seed)
        self.strict = strict
        self.strict_reproducible = strict_reproducible
        self.pimc_worlds = pimc_worlds
        self.max_turns = max_turns
        self.agent_factories = agent_factories
        self.game_factory = game_factory
        integrity = {
            "strict": self.strict,
            "strict_reproducible": self.strict_reproducible,
            "chance_seeded": True,
            "pimc_worlds": self.pimc_worlds,
            "reused_agent_instances": self.agent_factories is None,
            "seed": self.seed,
            "agent_seed_schedule": "v2: derive_seed(deal, agents:v2) + seat",
        }
        self.metadata: dict[str, Any] = {**integrity, "integrity": integrity}

    def run(self) -> dict[str, AgentMetrics]:
        """Run the benchmark and return metrics per agent."""
        labels = list(self.agents.keys())
        metrics = {label: AgentMetrics(label=label) for label in labels}
        observed: set[tuple[str, int]] = set()

        for game_num in range(self.num_games):
            match_seed = self.seed + game_num
            game = self._game_for(match_seed)
            agent_list = self._agents_for(labels, derive_seed(match_seed, "agents:v2"), game)
            result = run_match(
                game,
                agent_list,
                chance_seed=derive_seed(match_seed, "chance:v2"),
                determinization_seed=match_seed,
                strict=self.strict,
                strict_reproducible=self.strict_reproducible,
                pimc_worlds=self.pimc_worlds,
                max_turns=self.max_turns,
            )

            observed.update(zip(labels, result.pimc_worlds, strict=True))
            for i, lbl in enumerate(labels):
                metrics[lbl].record_match_result(result, i)

            if self.verbose and (game_num + 1) % 10 == 0:
                print(f"  Game {game_num + 1}/{self.num_games}")

        if observed:
            budgets = budget_summary(observed)
            self.metadata["pimc_worlds"] = self.metadata["integrity"]["pimc_worlds"] = budgets
        if self.verbose:
            print(f"\nBenchmark Results ({self.game.name}):")
            print("-" * 60)
            for lbl in labels:
                print(f"  {metrics[lbl].summary()}")

        return metrics

    def _agents_for(self, labels: list[str], seed: int, game: Game | None = None) -> list[Any]:
        if self.agent_factories is None:
            return [self.agents[lbl] for lbl in labels]
        return match_agents(
            game or self.game, [self.agent_factories[label] for label in labels], seed
        )

    def _game_for(self, seed: int) -> Game:
        if self.game_factory is None:
            return self.game
        return self.game_factory(seed)
