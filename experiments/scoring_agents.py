"""Agent factory adapters used by the scoring framework."""

from __future__ import annotations

from agents.base import Agent
from engine.game import Game
from experiments.scoring_types import AgentFactory
from experiments.search_benchmarking import (
    SearchBenchmarkProfile,
    build_search_benchmark_agent,
)


def keyed_agent_factory(
    model_key: str,
    *,
    profile: SearchBenchmarkProfile,
) -> AgentFactory:
    """Build a scoring factory for any registered benchmark/agent key."""

    def factory(game: Game, seed: int) -> Agent:
        return build_search_benchmark_agent(model_key, game=game, profile=profile, seed=seed)

    return factory


__all__ = ["keyed_agent_factory"]
