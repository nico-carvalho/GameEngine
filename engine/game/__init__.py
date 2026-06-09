"""Abstract game interface — subpackage split.

This used to be a single 600-line ``engine/game.py`` module. It's now
three focused modules behind a re-export shim:

* :mod:`engine.game.types` — ``GameType`` flags, ``State``/``Action``
  TypeVars, and the module-level ``HEURISTIC_RANGE`` default.
* :mod:`engine.game.bucket` — ``bucket_outcomes`` helper used by every
  stochastic game's ``chance_outcomes_bucketed``.
* :mod:`engine.game.base`  — the ``Game`` ABC that every concrete
  rules engine subclasses.

The public API (``from engine.game import Game, GameType, bucket_outcomes,
State, Action``) is unchanged — downstream modules, CLIs, and tests
keep working without edits.
"""

from __future__ import annotations

from engine.game.base import Game
from engine.game.bucket import bucket_outcomes
from engine.game.types import Action, GameType, State

__all__ = [
    "Action",
    "Game",
    "GameType",
    "State",
    "bucket_outcomes",
]
