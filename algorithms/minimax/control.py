"""Search-local node counts, deadline and transposition table lifetime."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from algorithms.minimax.transposition import _TTEntry

if TYPE_CHECKING:
    from algorithms.minimax.search import SearchContext


@dataclass
class _SearchCounter:
    nodes: int = 0

    def bump(self) -> None:
        self.nodes += 1


@dataclass
class _SearchControl:
    """Mutable search control for deadlines and bound-aware TT caching."""

    deadline: float | None = None
    timed_out: bool = False
    cache_enabled: bool = False
    tt_hits: int = 0
    tt_stores: int = 0
    tt: dict[Any, _TTEntry] = field(default_factory=dict)

    def check_deadline(self) -> None:
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            self.timed_out = True
            raise _SearchTimeout


class _SearchTimeout(Exception):
    """Internal non-error used to return the last completed iterative result."""

    pass


def _tick(ctx: SearchContext) -> None:
    if ctx.counter is not None:
        ctx.counter.bump()
    if ctx.control is not None:
        ctx.control.check_deadline()
