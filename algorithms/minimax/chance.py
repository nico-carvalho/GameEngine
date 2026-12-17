"""Exact, bucketed and seeded sparse chance expansion."""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from algorithms.minimax.search import SearchContext


class ChanceSampling:
    """Progressive chance-node sampling configuration.

    Combines two complementary speedups for expectimax / MCTS chance nodes:

    1. **Bucketing** (explicit approximation): when ``outcome_mode`` is
       ``"bucketed"``, uses ``game.chance_outcomes_bucketed``. Stable defaults
       enumerate exact outcomes because representatives can change later
       legality, ordering, and information.

    2. **Sparse sampling** (Kearns & Mansour, 2002): at chance nodes
       deeper than ``full_above_depth``, randomly keep only
       ``max_samples`` outcomes, re-weighted by their original
       probabilities (Monte-Carlo estimate of the expectation). This is
       an *approximation* — same root state may yield different values
       across runs — but tuning ``max_samples`` + a fixed ``seed`` gives
       a controllable speed/quality trade-off.

    Progressive behaviour: chance nodes near the root (shallow search
    depth remaining) are expanded fully (exact list by default, no sampling);
    deeper nodes shrink to ``max_samples``. This mirrors real engines:
    the marginal value of the 48th outcome at the leaves is tiny, while
    at the root it drives the whole decision.

    Defaults (``ChanceSampling()`` with no args) mean exact outcomes with no
    sparse sampling.
    """

    __slots__ = ("max_samples", "full_above_depth", "seed", "outcome_mode", "_rng")

    def __init__(
        self,
        max_samples: int | None = None,
        full_above_depth: int = 2,
        seed: int | None = None,
        outcome_mode: str = "exact",
    ) -> None:
        if outcome_mode not in {"exact", "bucketed"}:
            raise ValueError("outcome_mode must be 'exact' or 'bucketed'")
        self.max_samples = max_samples
        self.full_above_depth = full_above_depth
        self.seed = seed
        self.outcome_mode = outcome_mode
        self._rng = random.Random(seed)

    def should_sample(self, depth: int) -> bool:
        """True when sparse subsampling should run at this remaining depth.

        Renamed from ``sparse`` (docs/archive/REFACTOR.md N1): the old name read like
        a boolean property rather than a decision predicate, and was
        easy to confuse with "returns a sparse list". ``sparse`` is
        kept as a thin alias for backward compatibility.
        """
        return (
            self.max_samples is not None and self.max_samples > 0 and depth <= self.full_above_depth
        )

    def subsample(self, outcomes: list[tuple[Any, float]]) -> list[tuple[Any, float]]:
        """Re-sample ``outcomes`` down to ``max_samples`` entries, re-weighted.

        Renamed from ``sample`` (docs/archive/REFACTOR.md N2): the old name collided
        with every other "draw one thing at random" API in the framework
        (``_sample_chance``, ``sample_determinization``) but this method
        does a *set-level* subsampling of the whole outcome list, so
        ``subsample`` reads more accurately. ``sample`` is kept as a
        thin alias for backward compatibility.
        """
        k = self.max_samples or 0
        if k <= 0 or len(outcomes) <= k:
            return outcomes
        actions = [a for a, _ in outcomes]
        weights = [p for _, p in outcomes]
        # Draw K with replacement proportional to probability; re-weight
        # each sample by 1/K so the expectation is unbiased.
        picks = self._rng.choices(range(len(actions)), weights=weights, k=k)
        inv_k = 1.0 / k
        # Merge duplicates so we don't redo the same state K times.
        merged: dict[int, float] = {}
        for idx in picks:
            merged[idx] = merged.get(idx, 0.0) + inv_k
        return [(actions[idx], p) for idx, p in merged.items()]

    # --- backward-compat aliases (deprecated) ------------------------
    sparse = should_sample
    sample = subsample


def _select_chance_outcomes(
    ctx: SearchContext,
    state: Any,
    depth: int,
) -> list[tuple[Any, float]]:
    """Pick the (bucketed, optionally sparse-sampled) chance outcome list.

    ``chance_outcomes_bucketed`` is a first-class hook on the ``Game``
    ABC that defaults to ``chance_outcomes`` — so we can call it
    directly without probing via ``getattr``. If ``sampling`` asks for
    sparse sampling at this depth, draws ``max_samples`` outcomes.
    """
    sampling = ctx.sampling
    outcomes = (
        ctx.game.chance_outcomes_bucketed(state)
        if sampling is not None and sampling.outcome_mode == "bucketed"
        else ctx.game.chance_outcomes(state)
    )
    if sampling is not None and sampling.should_sample(depth):
        outcomes = sampling.subsample(outcomes)
    return outcomes
