"""Seeded matches for one candidate against an opponent policy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from agents.base import Agent
from agents.profiles import seat_worlds
from engine.errors import MaxTurnsExceeded
from engine.game import Game
from engine.seeds import call_seeded_factory, derive_seed, resolve_seed
from experiments.match_metrics import seat_outcome
from experiments.match_runner import budget_summary, run_match
from experiments.parallel import seat_agent

AgentFactory = Callable[..., Agent]
GameFactory = Callable[..., Game]


@dataclass(frozen=True)
class HeadToHeadResult:
    games: int
    wins: int
    draws: int
    losses: int
    avg_reward: float
    clean_games: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def draw_rate(self) -> float:
        return self.draws / self.games if self.games else 0.0

    @property
    def loss_rate(self) -> float:
        return self.losses / self.games if self.games else 0.0


def play_series(
    game_factory: GameFactory,
    candidate_factory: AgentFactory,
    opponent_factory: AgentFactory,
    *,
    games: int = 4,
    max_turns: int = 10_000,
    seed: int | None = None,
    pimc_worlds: int | None = None,
) -> HeadToHeadResult:
    """Rotate seats or compare two solo runs per deal.

    Every attempt enters the denominator. Either side hitting a turn cap
    invalidates the round for both players and blocks course promotion.
    """
    if games < 1 or max_turns < 1:
        raise ValueError("games and max_turns must be >= 1")
    master = resolve_seed(seed)
    outcomes = {"win": 0, "draw": 0, "loss": 0}
    observed: set[tuple[str, int]] = set()
    reward_total = 0.0
    clean = 0
    for idx in range(games):
        deal = master + idx
        game = call_seeded_factory(game_factory, deal)
        seat = idx % game.num_players
        candidate = seat_agent(candidate_factory, game, deal + 10_000)
        rivals = [
            seat_agent(
                opponent_factory,
                game,
                deal + 20_000 if i == 0 else derive_seed(deal, f"arena:rival:{i}"),
            )
            for i in range(max(1, game.num_players - 1))
        ]

        observed.add(("candidate", seat_worlds(game, candidate, pimc_worlds)))
        observed.update(("opponent", seat_worlds(game, rival, pimc_worlds)) for rival in rivals)
        play = partial(
            run_match,
            game,
            chance_seed=deal,
            determinization_seed=deal,
            strict=True,
            strict_reproducible=True,
            max_turns=max_turns,
            pimc_worlds=pimc_worlds,
        )

        try:
            if game.num_players == 1:
                # Clone the same deal even for a non-seeded legacy factory.
                state = game.initial_state()
                result = play([candidate], initial_state=game.clone_state(state))
                rival = play(rivals, initial_state=game.clone_state(state))
                if not rival.score_eligible:
                    continue
                rewards = {0: result.rewards[0], 1: rival.rewards[0]}
            else:
                rivals.insert(seat, candidate)
                result = play(rivals)
                rewards = result.rewards
        except MaxTurnsExceeded:
            continue
        if not result.score_eligible:
            continue
        outcome = seat_outcome(rewards, seat)
        clean += 1
        reward_total += result.rewards[seat]
        outcomes[outcome] += 1
    return HeadToHeadResult(
        games,
        outcomes["win"],
        outcomes["draw"],
        outcomes["loss"],
        reward_total / games,
        clean,
        {
            "seed": master,
            "paired_solo": game.num_players == 1,
            "pimc_worlds": budget_summary(observed),
        },
    )
