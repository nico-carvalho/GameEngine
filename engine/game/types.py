"""Type variables, enums, and tiny value types for the ``Game`` ABC.

Kept tiny on purpose: imports from this module are zero-cost (no
dependencies) and every other engine module can pull in just the bits
it needs without forcing the whole ABC to load. That matters for
environments that only need the registry manifest (e.g. the web shell
landing page) to boot — they don't pay for numpy / game-rules imports.
"""

from __future__ import annotations

from enum import Flag, auto
from typing import TypeVar

State = TypeVar("State")
"""Type variable for a game's state type (owned by the game, mutable)."""

Action = TypeVar("Action")
"""Type variable for a game's action type (usually a tuple, dataclass, or int)."""


class GameType(Flag):
    """Bit flags describing a game's structural properties.

    These are not mutually exclusive — a game is typically the bitwise
    OR of one flag from each axis (information, chance, reward). See
    :attr:`engine.game.Game.game_type` for the default combination.
    """

    SEQUENTIAL = auto()
    PERFECT_INFORMATION = auto()
    IMPERFECT_INFORMATION = auto()
    DETERMINISTIC = auto()
    STOCHASTIC = auto()
    ZERO_SUM = auto()
    GENERAL_SUM = auto()
    COOPERATIVE = auto()


__all__ = ["Action", "GameType", "State"]
