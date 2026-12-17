"""Test public tournament execution through both serial and process paths."""

import subprocess
import sys
from functools import partial

import pytest

from agents.factory import AgentRequest
from agents.profiles import LEGACY_BATCH
from agents.random_agent import RandomAgent
from engine.parallel import AgentFactory, GameFactory
from experiments.tournament import Tournament


def _constant(game, state, pid):
    return 0.0


def _trace(parallel, factories):
    game = GameFactory("four_in_a_row")
    result = Tournament(
        game(),
        {label: RandomAgent() for label in factories},
        games_per_matchup=8,
        seed=13,
        game_factory=game,
        agent_factories=factories,
        parallel=parallel,
        num_workers=2,
        verbose=False,
    ).run()
    return [[m.action for m in r.moves] for r in result.matches]


@pytest.mark.multiprocess
def test_tournament_public_paths_agree():
    factories = {key: AgentFactory("random") for key in "AB"}
    serial = _trace(False, factories)
    assert len(serial) == 16 and len({tuple(row) for row in serial}) > 1
    assert _trace(True, factories) == serial


@pytest.mark.multiprocess
def test_parallel_tournament_strict_cap_reaches_parent_without_hanging():
    # A broken exception unpickler kills Pool's result thread. Bound the
    # entire tournament externally so this regression cannot hang pytest.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from agents.factory import AgentRequest
from engine.errors import MaxTurnsExceeded
from experiments.parallel import GameFactory
from experiments.tournament import Tournament

factory = GameFactory("four_in_a_row")
requests = {key: AgentRequest("random") for key in ("A", "B")}
tournament = Tournament(factory(), {k: v() for k, v in requests.items()},
    games_per_matchup=1, game_factory=factory, agent_factories=requests,
    max_turns=1, parallel=True, num_workers=2, seed=19, verbose=False)
try:
    tournament.run()
except MaxTurnsExceeded as error:
    assert error.game_name == tournament.game.name and error.max_turns == 1
    assert error.partial_result.capped and error.partial_result.num_turns == 1
    assert error.partial_result.pimc_worlds == (20, 20)
    assert len(error.partial_result.moves) == 1
else:
    raise AssertionError("Strict cap did not reach the parent")
""",
        ],
        check=True,
        timeout=30,
    )


@pytest.mark.multiprocess
@pytest.mark.parametrize("parallel", [False, True])
def test_mixed_worlds_follow_tournament_labels(parallel):
    game = GameFactory("odin", point_limit=1)
    factories = {"old": AgentRequest("random", profile=LEGACY_BATCH), "new": AgentRequest("random")}
    result = Tournament(
        game(),
        {label: RandomAgent() for label in factories},
        games_per_matchup=1,
        game_factory=game,
        agent_factories=factories,
        parallel=parallel,
        num_workers=2,
        verbose=False,
        seed=19,
    ).run()
    assert result.metadata["pimc_worlds"] == {"old": 1, "new": 20}
    assert len(result.matches) == 2 and all(m.score_eligible for m in result.matches)
    assert [m.pimc_worlds for m in result.matches] == [(1, 20), (20, 1)]


@pytest.mark.multiprocess
@pytest.mark.parametrize("prebuilt", [False, True])
def test_tournament_preserves_wrapped_and_prebuilt_requests(prebuilt):
    factory = GameFactory("odin", point_limit=1)
    requests = {
        "old": partial(AgentRequest("random", profile=LEGACY_BATCH)),
        "new": AgentRequest("random"),
    }
    agents = {label: recipe(19) for label, recipe in requests.items()}
    result = Tournament(
        factory(),
        agents,
        games_per_matchup=1,
        seed=19,
        game_factory=factory,
        agent_factories=None if prebuilt else requests,
        parallel=not prebuilt,
        num_workers=2,
        verbose=False,
    ).run()
    assert result.metadata["integrity"]["pimc_worlds"] == {"old": 1, "new": 20}
    assert [m.pimc_worlds for m in result.matches] == [(1, 20), (20, 1)]


@pytest.mark.multiprocess
def test_tournament_preserves_explicit_heuristic():
    factories = {"A": AgentFactory("heuristic", evaluator=_constant), "B": AgentFactory("random")}
    assert _trace(True, factories) == _trace(False, factories)


@pytest.mark.multiprocess
def test_tournament_uses_promoted_factory_in_both_modes(tmp_path):
    from engine.config_registry import ConfigRegistry
    from games.four_in_a_row.evaluation import DEFAULT_WEIGHTS

    reg = ConfigRegistry(str(tmp_path))
    reg.save("four_in_a_row", "heuristic", {**DEFAULT_WEIGHTS, "piece_center": -100})
    reg.mark_best("four_in_a_row", "heuristic")
    factories = {
        "A": AgentFactory("heuristic", config_dir=str(tmp_path)),
        "B": AgentFactory("random"),
    }
    assert _trace(True, factories) == _trace(False, factories)
