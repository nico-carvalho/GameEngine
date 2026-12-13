"""Named scoring suites and deterministic case generation."""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from engine.game import Game
from experiments.scoring_types import ScoringCase, ScoringSuite
from games.four_in_a_row.game import FourInARowGame
from games.four_in_a_row.openings import OpeningPosition
from games.four_in_a_row.state import FourInARowState

SCORING_SUITES: dict[str, ScoringSuite] = {
    "smoke": ScoringSuite(
        name="smoke",
        games_per_opponent=1,
        default_opponents=("random",),
    ),
    "fast": ScoringSuite(
        name="fast",
        games_per_opponent=2,
        default_opponents=("heuristic",),
    ),
    "promotion": ScoringSuite(
        name="promotion",
        games_per_opponent=4,
        default_opponents=("heuristic",),
        min_avg_reward=0.5,
    ),
    "rl_4ir": ScoringSuite(
        name="rl_4ir",
        games_per_opponent=1,
        default_opponents=(
            "heuristic",
            "mcts_trunc_8_fast",
            "alphabeta",
        ),
        opening_suite="standard",
        min_avg_reward=0.5,
    ),
}


def get_scoring_suite(name: str) -> ScoringSuite:
    try:
        return SCORING_SUITES[name]
    except KeyError as exc:
        known = ", ".join(sorted(SCORING_SUITES))
        raise ValueError(f"unknown scoring suite {name!r}; known: {known}") from exc


def override_suite(
    suite: ScoringSuite,
    *,
    opening_suite: str | None = None,
    opening_limit: int | None = None,
    games_per_opponent: int | None = None,
) -> ScoringSuite:
    """Return ``suite`` with CLI/runtime overrides applied."""

    if opening_suite is None and opening_limit is None and games_per_opponent is None:
        return suite
    return replace(
        suite,
        opening_suite=opening_suite if opening_suite is not None else suite.opening_suite,
        opening_limit=opening_limit if opening_limit is not None else suite.opening_limit,
        games_per_opponent=(
            games_per_opponent if games_per_opponent is not None else suite.games_per_opponent
        ),
    )


def build_scoring_cases(game_key: str, suite: ScoringSuite) -> list[ScoringCase]:
    """Build deterministic scoring cases for ``game_key`` and ``suite``."""

    if suite.games_per_opponent < 1:
        raise ValueError("games_per_opponent must be >= 1")
    if suite.opening_suite is None:
        return [
            ScoringCase(index=idx, key=f"seed_{idx:04d}") for idx in range(suite.games_per_opponent)
        ]
    if game_key != "four_in_a_row":
        raise ValueError("opening suites are currently implemented for four_in_a_row only")
    from games.four_in_a_row.openings import get_opening_suite

    openings = list(get_opening_suite(suite.opening_suite))
    if suite.opening_limit is not None:
        if suite.opening_limit < 1:
            raise ValueError("opening_limit must be >= 1")
        openings = openings[: suite.opening_limit]
    if not openings:
        raise ValueError(f"opening suite {suite.opening_suite!r} produced no cases")
    cases: list[ScoringCase] = []
    for repeat_idx in range(suite.games_per_opponent):
        for opening in openings:
            key = (
                opening.key if suite.games_per_opponent == 1 else f"{opening.key}#r{repeat_idx + 1}"
            )
            cases.append(
                ScoringCase(
                    index=len(cases),
                    key=key,
                    opening=opening.key,
                    opening_moves=opening.moves,
                    initial_state_factory=partial(_build_opening_state, opening),
                )
            )
    return cases


__all__ = [
    "SCORING_SUITES",
    "build_scoring_cases",
    "get_scoring_suite",
    "override_suite",
]


def _build_opening_state(opening: OpeningPosition, game: Game) -> FourInARowState:
    if not isinstance(game, FourInARowGame):
        raise TypeError("FourInARow opening requires FourInARowGame")
    return opening.build_state(game)
