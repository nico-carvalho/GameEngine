"""
Tournament runner for agent vs agent competition.

Runs round-robin or fixed matchups between multiple agents,
collecting statistics across many games. Supports parallel execution.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from engine.environment import MatchResult
from engine.game import Game
from engine.logging import get_logger
from engine.parallel import GameTask, ParallelGameRunner, match_agents
from engine.seeds import call_seeded_factory, derive_seed, resolve_seed
from experiments.match_runner import run_match

log = get_logger(__name__)


@dataclass
class TournamentResult:
    """Aggregated results from a tournament."""

    game_name: str
    agents: list[str]
    matches: list[MatchResult] = field(default_factory=list)
    wins: dict[str, int] = field(default_factory=dict)
    games_played: dict[str, int] = field(default_factory=dict)
    total_time_sec: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def win_rate(self, agent_label: str) -> float:
        played = self.games_played.get(agent_label, 0)
        return self.wins.get(agent_label, 0) / played if played else 0.0

    def summary(self) -> str:
        lines = [
            f"Tournament: {self.game_name}",
            f"Total matches: {len(self.matches)}",
            f"Total time: {self.total_time_sec:.1f}s",
            "",
        ]
        sorted_agents = sorted(
            self.agents,
            key=lambda a: self.win_rate(a),
            reverse=True,
        )
        for agent in sorted_agents:
            wr = self.win_rate(agent) * 100
            w = self.wins.get(agent, 0)
            g = self.games_played.get(agent, 0)
            lines.append(f"  {agent:>20s}: {w:>4d}/{g:<4d} wins ({wr:5.1f}%)")
        return "\n".join(lines)


class Tournament:
    """Run round-robin tournaments between agents.

    Args:
        game: The game to play.
        agents: Dict mapping label -> agent instance.
        games_per_matchup: Number of games per ordered pair of agents.
        verbose: Print progress.
        parallel: Use multiprocessing for game execution.
        num_workers: Number of worker processes (parallel mode).
        game_factory: Callable returning a fresh Game (required for parallel).
        agent_factories: Dict mapping label -> callable returning agent (required for parallel).
    """

    def __init__(
        self,
        game: Game,
        agents: dict[str, Any],
        games_per_matchup: int = 50,
        verbose: bool = True,
        parallel: bool = False,
        num_workers: int | None = None,
        game_factory: Callable[..., Game] | None = None,
        agent_factories: dict[str, Callable[..., Any]] | None = None,
        seed: int | None = 0,
        strict: bool = True,
        strict_reproducible: bool = True,
        pimc_worlds: int = 1,
        max_turns: int = 10_000,
    ) -> None:
        self.game = game
        self.agents = agents
        self.games_per_matchup = games_per_matchup
        self.verbose = verbose
        self.parallel = parallel
        self.num_workers = num_workers
        self.game_factory = game_factory
        self.agent_factories = agent_factories
        self.seed = resolve_seed(seed)
        self.strict = strict
        self.strict_reproducible = strict_reproducible
        self.pimc_worlds = pimc_worlds
        self.max_turns = max_turns

    def run(self) -> TournamentResult:
        """Execute the tournament and return results."""
        if self.parallel and self.game_factory and self.agent_factories:
            return self._run_parallel()
        return self._run_sequential()

    def _run_sequential(self) -> TournamentResult:
        """Original sequential execution."""
        labels = list(self.agents.keys())
        integrity = self._integrity_metadata(reused_agent_instances=self.agent_factories is None)
        result = TournamentResult(
            game_name=self.game.name,
            agents=labels,
            metadata={**integrity, "integrity": integrity},
        )
        for label in labels:
            result.wins[label] = 0
            result.games_played[label] = 0

        np = self.game.num_players
        matchups = self._generate_matchups(labels, np)

        t0 = time.perf_counter()

        match_index = 0
        for matchup_idx, agent_labels in enumerate(matchups):
            for _game_num in range(self.games_per_matchup):
                match_seed = self.seed + match_index
                # POLICY: delegate to ``experiments.match_runner.run_match``
                # so the "wrap imperfect-info seats with K=1 PIMC, build
                # the environment, run it" path lives in exactly one place.
                # See README § "Imperfect-Information Policy".
                game = self._game_for(match_seed)
                match = run_match(
                    game,
                    self._agents_for(game, agent_labels, match_seed),
                    chance_seed=match_seed,
                    determinization_seed=match_seed,
                    strict=self.strict,
                    strict_reproducible=self.strict_reproducible,
                    pimc_worlds=self.pimc_worlds,
                    max_turns=self.max_turns,
                )
                match_index += 1

                match.agent_labels = {i: agent_labels[i] for i in range(np)}
                result.matches.append(match)

                for lbl in agent_labels:
                    result.games_played[lbl] = result.games_played.get(lbl, 0) + 1

                winner = match.winner
                if winner is not None:
                    wlbl = agent_labels[winner]
                    result.wins[wlbl] = result.wins.get(wlbl, 0) + 1

            if self.verbose:
                log.info(
                    "  Matchup %d/%d: %s (%d games)",
                    matchup_idx + 1,
                    len(matchups),
                    " vs ".join(agent_labels),
                    self.games_per_matchup,
                )

        result.total_time_sec = time.perf_counter() - t0

        if self.verbose:
            # Summary is user-facing output, not a log record: stays on stdout
            # so callers can easily redirect the actual deliverable.
            print()
            print(result.summary())

        return result

    def _run_parallel(self) -> TournamentResult:
        """Parallel execution using multiprocessing."""
        assert self.game_factory is not None
        assert self.agent_factories is not None

        labels = list(self.agents.keys())
        integrity = self._integrity_metadata(reused_agent_instances=False)
        result = TournamentResult(
            game_name=self.game.name,
            agents=labels,
            metadata={**integrity, "integrity": integrity},
        )
        for label in labels:
            result.wins[label] = 0
            result.games_played[label] = 0

        np = self.game.num_players
        matchups = self._generate_matchups(labels, np)

        tasks: list[GameTask] = []
        task_labels: list[list[str]] = []
        match_index = 0
        for agent_labels in matchups:
            for _ in range(self.games_per_matchup):
                match_seed = self.seed + match_index
                af = [self.agent_factories[lbl] for lbl in agent_labels]
                tasks.append(
                    GameTask(
                        game_factory=self.game_factory,
                        agent_factories=af,
                        agent_labels=agent_labels,
                        max_turns=self.max_turns,
                        pimc_worlds=self.pimc_worlds,
                        chance_seed=match_seed,
                        determinization_seed=match_seed,
                        game_seed=match_seed,
                        strict=self.strict,
                        strict_reproducible=self.strict_reproducible,
                    )
                )
                task_labels.append(agent_labels)
                match_index += 1

        if self.verbose:
            log.info(
                "  Running %d games across %s workers...",
                len(tasks),
                str(self.num_workers) if self.num_workers else "auto",
            )

        t0 = time.perf_counter()
        runner = ParallelGameRunner(num_workers=self.num_workers)
        all_results = runner.run_games(tasks)
        result.total_time_sec = time.perf_counter() - t0

        for match, agent_labels in zip(all_results, task_labels, strict=True):
            result.matches.append(match)
            for lbl in agent_labels:
                result.games_played[lbl] = result.games_played.get(lbl, 0) + 1
            winner = match.winner
            if winner is not None:
                wlbl = agent_labels[winner]
                result.wins[wlbl] = result.wins.get(wlbl, 0) + 1

        if self.verbose:
            print()
            print(result.summary())

        return result

    # ------------------------------------------------------------------

    def _generate_matchups(self, labels: list[str], num_players: int) -> list[list[str]]:
        """Generate all ordered player arrangements."""
        if len(labels) < num_players:
            raise ValueError(
                f"Tournament needs at least {num_players} competitors for "
                f"a {num_players}-seat game (got {len(labels)})."
            )
        return [list(seats) for seats in itertools.permutations(labels, num_players)]

    def _agents_for(self, game: Game, labels: list[str], seed: int) -> list[Any]:
        if self.agent_factories is None:
            return [self.agents[lbl] for lbl in labels]
        return match_agents(
            game, [self.agent_factories[label] for label in labels], derive_seed(seed, "agents:v2")
        )

    def _game_for(self, seed: int) -> Game:
        if self.game_factory is None:
            return self.game
        return call_seeded_factory(self.game_factory, seed)

    def _integrity_metadata(self, *, reused_agent_instances: bool) -> dict[str, Any]:
        return {
            "strict": self.strict,
            "strict_reproducible": self.strict_reproducible,
            "chance_seeded": True,
            "pimc_worlds": self.pimc_worlds,
            "reused_agent_instances": reused_agent_instances,
            "seed": self.seed,
            "agent_seed_schedule": None
            if reused_agent_instances
            else "v2: derive_seed(deal, agents:v2) + seat",
        }
