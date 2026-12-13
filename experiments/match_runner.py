"""Pure match execution — no tournament / benchmark bookkeeping.

Before this module existed, the "run one match with a list of agents,
wrapping imperfect-info seats in a determinization layer" code lived
inside :class:`experiments.tournament.Tournament._run_sequential`. The
same snippet was copy-pasted into :mod:`experiments.benchmark` and
into the GA tuner's fitness function. Each copy had subtly different
bookkeeping around what to do when a match terminated abnormally.

Extracting it here gives every match-playing caller (tournaments,
benchmarks, fitness eval) the same determinization + environment
construction path, so a fix to the "did this match time out" handling
only needs to land in one place.

This module depends only on ``engine.*`` and ``agents.determinization`` —
nothing here knows about aggregation (wins / Elo / fitness), so it
can be pulled into the GA tuner without creating a tournament-tuner
dependency cycle.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agents.determinization import wrap_if_imperfect
from engine.environment import Environment, MatchObserver, MatchResult
from engine.game import Game
from engine.seeds import derive_seed


def run_match(
    game: Game,
    agents: Sequence[Any],
    *,
    chance_seed: int | None = None,
    determinization_seed: int | None = None,
    strict: bool = True,
    strict_reproducible: bool = False,
    pimc_worlds: int = 1,
    max_turns: int = 10_000,
    initial_state: Any | None = None,
    log_aborts: bool = True,
    observer: MatchObserver | None = None,
) -> MatchResult:
    """Play a single match of ``game`` between ``agents``.

    Wraps every seat with :func:`agents.determinization.wrap_if_imperfect`
    so perfect-information games see the unwrapped agent while
    imperfect-information seats get their K-world determinization
    policy (framework policy; see README § *Imperfect-Information Policy*).

    Args:
        game: Prepared :class:`Game` instance. *Not* re-constructed —
            callers wanting fresh state across matches should pass a
            new instance each call (or use :class:`engine.parallel.GameFactory`).
        agents: One agent per seat, in ``player_id`` order.
        chance_seed: Seed the chance-node RNG inside the environment.
            ``None`` = non-deterministic. Required in strict-reproducible
            mode on stochastic games.
        determinization_seed: Seed for imperfect-information PIMC
            wrappers. Defaults to ``chance_seed`` when omitted, so
            benchmark and tuning matches are reproducible from one seed.
        strict: Forwarded to :class:`Environment`. ``True`` (the
            default) raises typed exceptions on illegal actions.
        strict_reproducible: Forwarded to :class:`Environment`. When
            ``True`` on a stochastic game, omitting ``chance_seed``
            raises :class:`engine.errors.ReproducibilityError`.
        pimc_worlds: Number of determinization worlds used by the
            imperfect-info wrapper. ``1`` is the minimum that still
            prevents hidden-info leakage.
        max_turns: Safety cap on total actions. Hitting the cap in
            strict mode raises :class:`engine.errors.MaxTurnsExceeded`.
        log_aborts: When ``False`` suppress lenient-mode warning logs for
            expected aborts such as GA candidates hitting a turn cap.

    Returns:
        The :class:`MatchResult` produced by the environment, including
        rewards, move log, and timings.
    """
    wrapper_seed = chance_seed if determinization_seed is None else determinization_seed
    wrapped = [
        wrap_if_imperfect(
            a,
            game,
            num_worlds=pimc_worlds,
            seed=derive_seed(wrapper_seed, f"world:v2:{seat}")
            if wrapper_seed is not None
            else None,
        )
        for seat, a in enumerate(agents)
    ]
    env = Environment(
        game=game,
        agents=wrapped,
        chance_seed=chance_seed,
        strict=strict,
        strict_reproducible=strict_reproducible,
        max_turns=max_turns,
        initial_state=initial_state,
        log_aborts=log_aborts,
        observer=observer,
    )
    return env.run()


__all__ = ["run_match"]
