"""Check the real profiler factory without running a full match for every budget."""

import json
import subprocess
import sys
from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from agents.defaults import VALID_AGENT_KEYS
from experiments.search_benchmarking import (
    MATRIX_PROFILES,
    SEARCH_PROFILES,
    build_search_benchmark_agent,
    resolved_agent_settings,
    stable_case_seeds,
)
from experiments.search_profile_runner import ProfileRequest
from games.registry import get_game_keys, get_game_spec


def request(key, model):
    return ProfileRequest(key, model, 19, MATRIX_PROFILES["tiny"], 3)


@pytest.mark.parametrize("profile", SEARCH_PROFILES.values(), ids=SEARCH_PROFILES.keys())
@pytest.mark.parametrize("model", ["mcts", "mcts_trunc_8_fast"])
@pytest.mark.parametrize("key", ["four_in_a_row", "odin"])
def test_profiler_and_benchmark_resolve_the_same_tree_policy(key, model, profile):
    worlds = profile.worlds(key)
    plan = ProfileRequest(key, model, 19, profile, worlds).resolve()
    game, agents = plan.build()
    profiled = resolved_agent_settings(agents[plan.model_pid], game)
    benchmark = build_search_benchmark_agent(
        model, game=game, seed=plan.agent_seeds[plan.model_pid], profile=profile
    )
    assert profiled == resolved_agent_settings(benchmark, game)
    assert profiled["tree_reuse_requested"] is (profile.name == "tournament")
    assert profiled["tree_reuse_effective"] is (
        profile.name == "tournament" and key == "four_in_a_row"
    )
    assert profiled["outer_pimc_worlds"] == (worlds if key == "odin" else 0)


def test_historical_profile_request_keeps_tree_reuse_and_explicit_false_wins():
    raw = asdict(request("four_in_a_row", "mcts"))
    assert raw["profile"].pop("reuse_tree") is False
    old = ProfileRequest.from_dict(raw).resolve()
    _, agents = old.build()
    assert agents[old.model_pid].reuse_tree
    raw["profile"]["reuse_tree"] = False
    current = ProfileRequest.from_dict(raw).resolve()
    _, agents = current.build()
    assert not agents[current.model_pid].reuse_tree


@pytest.mark.parametrize("key", get_game_keys())
def test_profile_seed_streams_and_round_trip(key):
    spec = get_game_spec(key)
    original = replace(request(key, "random"), num_players=spec.max_players)
    with pytest.raises(FrozenInstanceError):
        original.seed = 0
    restored = ProfileRequest.from_dict(json.loads(json.dumps(asdict(original))))
    plan = restored.resolve()
    assert plan == original.resolve()
    assert plan.seed_metadata() == stable_case_seeds(19, key, spec.max_players)
    streams = [plan.deal_seed, plan.chance_seed, *plan.agent_seeds, *plan.determinization_seeds]
    assert len(set(streams)) == 2 + 2 * spec.max_players
    game, agents = plan.build()
    assert len(agents) == game.num_players == spec.max_players
    assert len({id(agent) for agent in agents}) == len(agents)
    from random import Random

    for agent, seed in zip(agents, plan.agent_seeds, strict=True):
        assert agent._rng.getstate() == Random(seed).getstate()


@pytest.mark.multiprocess
def test_effective_profile_settings_survive_a_fresh_interpreter():
    requests = [request(key, model) for key in get_game_keys() for model in VALID_AGENT_KEYS]
    expected = []
    for req in requests:
        plan = req.resolve()
        game, agents = plan.build()
        settings = resolved_agent_settings(
            agents[plan.model_pid], game, pimc_worlds=req.pimc_worlds
        )
        expected.append([asdict(plan), settings])
    script = """
import json, sys
from dataclasses import asdict
from experiments.search_profile_runner import ProfileRequest
from experiments.search_benchmarking import resolved_agent_settings
rows=[]
for data in json.load(sys.stdin):
    plan=ProfileRequest.from_dict(data).resolve()
    game,agents=plan.build()
    settings=resolved_agent_settings(agents[plan.model_pid],game,pimc_worlds=plan.request.pimc_worlds)
    rows.append([asdict(plan),settings])
print(json.dumps(rows,allow_nan=False))
"""
    actual = subprocess.check_output(
        [sys.executable, "-c", script],
        text=True,
        input=json.dumps([asdict(req) for req in requests]),
        timeout=90,
    )
    assert json.loads(actual) == json.loads(json.dumps(expected, allow_nan=False))


@pytest.mark.parametrize(
    "invalid",
    [
        {"num_players": True},
        {"num_players": 3},
        {"seed": True},
        {"model_key": "human"},
        {"model_key": "unknown"},
        {"pimc_worlds": 0},
        {"pimc_worlds": True},
    ],
)
def test_invalid_profile_requests(invalid):
    with pytest.raises(ValueError):
        replace(request("checkers", "random"), **invalid).resolve()
