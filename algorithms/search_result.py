"""Shared search-result structures.

Search agents still expose the simple ``select_action`` contract, but
training, belief aggregation, and diagnostics need root-level policy
information. These dataclasses provide a compact, algorithm-neutral
container for that richer payload.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ActionScore:
    """One root action's search statistics."""

    action: Any
    value: float | None = None
    visits: int = 0
    prior: float | None = None


@dataclass(frozen=True)
class SearchResult:
    """Root-level result returned by search implementations on request."""

    chosen_action: Any
    action_scores: dict[Any, ActionScore] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    node_count: int = 0
    simulation_count: int = 0
    root_value: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
