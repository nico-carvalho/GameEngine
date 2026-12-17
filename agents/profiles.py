"""Budget profiles shared by clients and workers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from engine.game import Game

if TYPE_CHECKING:
    from agents.base import Agent


@dataclass(frozen=True)
class AgentProfile:
    """Shared settings for play and explicitly requested experimental budgets."""

    name: str
    mcts_iterations: int
    #: Number of determinization worlds used by
    #: ``DeterminizationWrapper`` on imperfect-info games. ``1`` is the
    #: minimum that still prevents cheating; higher values improve
    #: decision quality at linear cost.
    pimc_worlds: int
    alphabeta_time_limit_sec: float | None = None


INTERACTIVE: AgentProfile = AgentProfile(
    name="interactive",
    mcts_iterations=500,
    pimc_worlds=20,
)
"""Profile for human-facing play (web UI, CLI play_game).

Favours decision quality over throughput because the agent is making
one move at a time with a human waiting.
"""

# The names are persisted in reports. Both select the GUI playing strength.
TOURNAMENT = replace(INTERACTIVE, name="tournament")
LEGACY_BATCH = AgentProfile("legacy_batch", mcts_iterations=300, pimc_worlds=1)


def play_worlds(
    game: Game | str, override: int | None = None, *, profile: AgentProfile = INTERACTIVE
) -> int:
    """Resolve the outer PIMC count. Internal belief agents bypass this wrapper."""
    if override is None and (
        profile.name not in {INTERACTIVE.name, TOURNAMENT.name}
        or profile.pimc_worlds != INTERACTIVE.pimc_worlds
    ):
        override = profile.pimc_worlds
    if override is not None:
        if type(override) is not int or override < 1:
            raise ValueError("pimc_worlds must be >= 1")
        return override
    if isinstance(game, str):
        solo = game in {"solitaire", "solitaire_legacy"}
    else:
        solo = getattr(game, "rules_variant", None) in {"classic_klondike", "legacy_any_rank"}
    return 4 if solo else INTERACTIVE.pimc_worlds


def seat_worlds(game: Game, agent: Agent, override: int | None = None) -> int:
    """Resolve the actual seat, including legacy agents without profile metadata."""
    return play_worlds(game, override, profile=getattr(agent, "play_profile", INTERACTIVE))


GA_OPPONENT: AgentProfile = AgentProfile(
    name="ga_opponent",
    mcts_iterations=100,
    pimc_worlds=1,
)
"""Profile for the genetic tuner's sparring partner.

The tuner evaluates thousands of configurations per generation; the
MCTS opponent only needs to be "strong enough to produce a meaningful
win-rate signal", not tournament strength. 100 iterations keeps each
fitness eval fast.
"""


ALL_PROFILES: dict[str, AgentProfile] = {
    INTERACTIVE.name: INTERACTIVE,
    TOURNAMENT.name: TOURNAMENT,
    LEGACY_BATCH.name: LEGACY_BATCH,
    GA_OPPONENT.name: GA_OPPONENT,
}


PIMC_WORLDS_BY_PROFILE: dict[str, int] = {p.name: p.pimc_worlds for p in ALL_PROFILES.values()}
