"""Typed experiment configuration.

Before this module existed, each experiment script (``cli/run_tournament``,
``cli/benchmark_agents``, ``cli/tune_heuristic``) assembled its own
``dict[str, Any]`` from parsed ``argparse`` output. That has three
drawbacks:

1. There's no single place to document *what* knobs exist (you have to
   read each CLI's ``argparse`` calls).
2. Passing a configured run to :mod:`experiments.logger` requires every
   caller to remember to include seed / parallel / num_workers / … —
   omissions only show up in the persisted run record.
3. There's no static type check that the caller is wiring integers
   where integers are expected and strings where strings are expected.

This module fixes that with one :class:`ExperimentConfig` dataclass
that every experiment script can populate from its local ``args``
namespace. The dataclass is frozen so mid-run mutation is a runtime
error rather than a silent correctness bug, and it exposes a
``to_dict`` helper for logging.

This is intentionally scoped narrowly to the inputs that *affect the
run* — labels, output directories, and visualisation knobs stay out of
scope and live in each CLI's ``args`` namespace.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional, Sequence

from agents.defaults import TOURNAMENT, AgentProfile


@dataclass(frozen=True)
class ExperimentConfig:
    """Typed, frozen configuration for an experimental run.

    Used by :mod:`experiments.tournament`, :mod:`experiments.benchmark`,
    and (via the GA tuner) :mod:`algorithms.evolutionary.genetic` as a
    single parameter object instead of a sprawling ``**kwargs`` dict.

    Attributes:
        game_key: The key in :mod:`games.registry` (e.g. ``"kingdomino"``).
        agent_names: Agent-factory keys (from
            :data:`agents.defaults.VALID_AGENT_KEYS`) in seat order.
            Duplicates are permitted for self-play; callers that want
            unique display labels build them from these names.
        seed: Master RNG seed. ``None`` = non-deterministic.
        num_players: Player count override. ``None`` = use the game's
            ``default_players``.
        games_per_matchup: Games per matchup (tournaments) or total games
            (benchmarks).
        parallel: Run matches in parallel (``ParallelGameRunner``).
        num_workers: Worker count for parallel mode. ``None`` = auto
            (``cpu_count - 1``).
        strict_reproducible: When ``True``, construct environments with
            ``strict_reproducible=True``. Raises :class:`ReproducibilityError`
            for stochastic games run without a seed.
        profile: The :class:`AgentProfile` used for all agents that
            don't override their own factory args.
        extra: Escape hatch for per-experiment knobs (e.g. benchmark
            CLI's ``--no-elo``). Kept narrow on purpose; promote a
            frequently-used ``extra`` entry to a first-class field.
    """

    game_key: str
    agent_names: Sequence[str]
    seed: Optional[int] = None
    num_players: Optional[int] = None
    games_per_matchup: int = 50
    parallel: bool = False
    num_workers: Optional[int] = None
    strict_reproducible: bool = False
    profile: AgentProfile = TOURNAMENT
    extra: Dict[str, Any] = field(default_factory=dict)

    # Freeze constant lists/dicts by default but allow the extra bag to
    # be an ordinary dict — callers may pre-populate it before freezing.
    def __post_init__(self) -> None:
        # ``Sequence`` is invariant to tuple/list; coerce to tuple for
        # hashability / immutability. ``object.__setattr__`` is the
        # canonical way to mutate a frozen dataclass from its own
        # ``__post_init__``.
        object.__setattr__(self, "agent_names", tuple(self.agent_names))

    # ------------------------------------------------------------------
    # Convenience conversions
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable dict for :mod:`experiments.logger`.

        The ``profile`` field is collapsed to its ``name`` so the
        persisted config record doesn't carry a reference to the whole
        dataclass (which would need custom JSON encoding).
        """
        d = asdict(self)
        d["profile"] = self.profile.name
        d["agent_names"] = list(self.agent_names)
        return d

    def with_overrides(self, **overrides: Any) -> "ExperimentConfig":
        """Return a copy with selected fields overridden.

        Kept as an explicit helper rather than leaning on
        :func:`dataclasses.replace` so signatures are discoverable via
        IDE autocomplete.
        """
        import dataclasses
        return dataclasses.replace(self, **overrides)


__all__ = ["ExperimentConfig"]
