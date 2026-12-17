"""Tests for :func:`experiments.match_runner.run_match` (docs/archive/REFACTOR.md §8-C)."""

from __future__ import annotations

import pytest

from agents.factory import AgentRequest
from agents.profiles import INTERACTIVE, LEGACY_BATCH
from agents.random_agent import RandomAgent
from engine.errors import ReproducibilityError
from experiments.arena import play_series
from experiments.benchmark import Benchmark
from experiments.match_runner import run_match
from experiments.parallel import GameFactory
from experiments.tournament import Tournament
from games.registry import make_game


class _ResetCountingAgent(RandomAgent):
    def __init__(self, seed=None):
        super().__init__(seed=seed)
        self.reset_count = 0

    def reset(self) -> None:
        self.reset_count += 1
        super().reset()


def test_run_match_plays_to_terminal() -> None:
    # Use Kingdomino (perfect-info) so there's no PIMC wrapper in play
    # and ``RandomAgent`` is driven by an explicit seed: this keeps the
    # test deterministic regardless of suite ordering.
    game = make_game("kingdomino", num_players=2, seed=1)
    result = run_match(
        game,
        [RandomAgent(seed=7), RandomAgent(seed=13)],
        chance_seed=1,
        strict=False,
    )
    assert result.terminated_cleanly is True
    assert result.num_turns > 0


def test_run_match_respects_strict_reproducible() -> None:
    game = make_game("schotten_totten")
    with pytest.raises(ReproducibilityError):
        run_match(
            game,
            [RandomAgent(), RandomAgent()],
            strict_reproducible=True,  # no chance_seed → should raise
        )


def test_run_match_is_deterministic_with_seed() -> None:
    game1 = make_game("kingdomino", num_players=2, seed=1)
    game2 = make_game("kingdomino", num_players=2, seed=1)
    a = run_match(game1, [RandomAgent(seed=7), RandomAgent(seed=11)], chance_seed=13, strict=False)
    b = run_match(game2, [RandomAgent(seed=7), RandomAgent(seed=11)], chance_seed=13, strict=False)
    # Same seeds + same rule set + pure-random agents → same rewards.
    assert a.rewards == b.rewards


def test_run_match_resets_agents_at_match_start() -> None:
    game = make_game("four_in_a_row")
    agents = [_ResetCountingAgent(seed=1), _ResetCountingAgent(seed=2)]

    run_match(game, agents, chance_seed=1, strict=True, max_turns=80)
    run_match(game, agents, chance_seed=2, strict=True, max_turns=80)

    assert [agent.reset_count for agent in agents] == [2, 2]


@pytest.mark.parametrize("mode", ["arena", "benchmark", "tournament"])
def test_batch_reports_preserve_budget_changes_between_deals(mode):
    profiles = iter((LEGACY_BATCH, INTERACTIVE))

    def candidate(game, seed):
        return AgentRequest("random", profile=next(profiles))(seed, game=game)

    game = GameFactory("odin", point_limit=1)
    factories = {"candidate": candidate, "opponent": AgentRequest("random")}
    agents = {name: RandomAgent() for name in factories}
    if mode == "arena":
        report = play_series(game, candidate, factories["opponent"], games=2, seed=19).metadata
    elif mode == "benchmark":
        bench = Benchmark(
            game(), agents, num_games=2, game_factory=game, agent_factories=factories, seed=19
        )
        bench.run()
        report = bench.metadata["integrity"]
    else:
        result = Tournament(
            game(),
            agents,
            games_per_matchup=1,
            game_factory=game,
            agent_factories=factories,
            seed=19,
        ).run()
        assert [match.pimc_worlds for match in result.matches] == [(1, 20), (20, 20)]
        report = result.metadata["integrity"]
    assert report["pimc_worlds"] == {"candidate": [1, 20], "opponent": 20}
