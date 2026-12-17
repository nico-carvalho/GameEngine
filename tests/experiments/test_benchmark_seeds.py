"""Regression coverage from tests/test_cleanup.py at 11ff0c4."""

from __future__ import annotations

import sys
from functools import partial

import pytest

from agents.factory import AgentRequest
from agents.profiles import LEGACY_BATCH
from agents.random_agent import RandomAgent
from cli import benchmark_agents
from experiments.benchmark import Benchmark
from games.four_in_a_row.game import FourInARowGame
from games.registry import make_game


@pytest.mark.parametrize("use_factories", [False, True])
@pytest.mark.parametrize("override", [None, 3])
def test_benchmark_samples_actual_agents(monkeypatch, use_factories, override):
    from experiments import match_runner

    calls = []
    wrap = match_runner.wrap_if_imperfect

    def observe(*args, **kwargs):
        calls.append(kwargs["num_worlds"])
        return wrap(*args, **kwargs)

    monkeypatch.setattr(match_runner, "wrap_if_imperfect", observe)
    game = make_game("odin", seed=19)
    requests = {
        "old": partial(AgentRequest("random", profile=LEGACY_BATCH)),
        "new": AgentRequest("random"),
    }
    agents = {label: factory(19, game=game) for label, factory in requests.items()}
    if use_factories:
        agents = dict.fromkeys(requests, RandomAgent())
    bench = Benchmark(
        game,
        agents,
        num_games=1,
        seed=19,
        max_turns=1,
        strict=False,
        agent_factories=requests if use_factories else None,
        pimc_worlds=override,
    )
    bench.run()
    assert calls == ([1, 20] if override is None else [3, 3])
    assert bench.metadata["integrity"]["pimc_worlds"] == (override or {"old": 1, "new": 20})


@pytest.mark.parametrize("players", [2, 3, 4])
def test_benchmark_duplicate_seats_and_omitted_seed(monkeypatch, capsys, players):
    captured = []

    class CaptureBenchmark(Benchmark):
        def run(self):
            captured.append(self)
            return {}

    monkeypatch.setattr(benchmark_agents, "Benchmark", CaptureBenchmark)
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--game", "kingdomino", "--agents", *(["random"] * players), "--games", "1"],
    )
    benchmark_agents.main()
    bench = captured[0]
    assert list(bench.agents) == [f"Random #{seat + 1}" for seat in range(players)]
    assert isinstance(bench.seed, int)
    assert bench.metadata["seed"] == bench.seed
    assert f"Master seed: {bench.seed}" in capsys.readouterr().out
    for seat, (actual, expected) in enumerate(
        zip(bench._agents_for(list(bench.agents), bench.seed), bench.agents.values(), strict=True)
    ):
        assert actual.label == expected.label
        assert actual._rng.getstate() == RandomAgent(seed=bench.seed + seat)._rng.getstate()


def test_seeded_benchmark_reproduces_complete_action_trace(monkeypatch):
    import experiments.benchmark as module

    run_match = module.run_match
    traces = []

    def capture(*args, **kwargs):
        result = run_match(*args, **kwargs)
        traces.append((result.rewards, [(move.player_id, move.action) for move in result.moves]))
        return result

    monkeypatch.setattr(module, "run_match", capture)
    for _ in range(2):
        bench = Benchmark(
            FourInARowGame(),
            {"a": RandomAgent(), "b": RandomAgent()},
            num_games=3,
            verbose=False,
            seed=71,
            agent_factories={
                "a": lambda seed=None: RandomAgent(seed=seed),
                "b": lambda seed=None: RandomAgent(seed=seed),
            },
        )
        bench.run()
    assert traces[:3] == traces[3:]
