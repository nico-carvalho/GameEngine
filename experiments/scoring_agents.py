"""Agent factory adapters used by the scoring framework."""

from __future__ import annotations

from agents.base import Agent
from agents.defaults import TOURNAMENT, VALID_AGENT_KEYS, create_agent
from engine.game import Game
from experiments.scoring_types import AgentFactory
from experiments.search_benchmarking import (
    SearchBenchmarkProfile,
    build_search_benchmark_agent,
    search_model_keys,
)


def keyed_agent_factory(
    model_key: str,
    *,
    profile: SearchBenchmarkProfile,
    rl_checkpoint_dir: str,
) -> AgentFactory:
    """Build a scoring factory for any registered benchmark/agent key."""

    def factory(game: Game, seed: int) -> Agent:
        if model_key in search_model_keys():
            return build_search_benchmark_agent(
                model_key,
                game=game,
                profile=profile,
                seed=seed,
                rl_checkpoint_dir=rl_checkpoint_dir,
            )
        if model_key in VALID_AGENT_KEYS:
            return create_agent(model_key, game=game, profile=TOURNAMENT, seed=seed)
        raise ValueError(f"unknown scoring model key: {model_key}")

    return factory


__all__ = ["keyed_agent_factory"]
