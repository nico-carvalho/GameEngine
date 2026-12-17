"""Per-search entries, symmetry-aware keys, bounds and principal variation ordering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from algorithms.minimax.search import SearchContext


@dataclass
class _TTEntry:
    value: float
    bound: str = "exact"
    best_action: Any | None = None

    def tighten(self, alpha: float, beta: float) -> tuple[float, float]:
        """Only non-exact entries narrow the search window."""
        if self.bound == "lower":
            alpha = max(alpha, self.value)
        elif self.bound == "upper":
            beta = min(beta, self.value)
        return alpha, beta


def _tt_key(
    ctx: SearchContext,
    state: Any,
    depth: int,
    root_player: int,
    node_kind: str,
) -> Any | None:
    control = ctx.control
    if control is None or not control.cache_enabled or depth <= 0:
        return None
    state_key = (
        ctx.game.state_key(state)
        if ctx.evaluator_symmetry_invariant
        else ctx.game.tree_reuse_key(state)
    )
    if state_key is None:
        return None
    return (state_key, depth, root_player, node_kind)


def _tt_action(ctx: SearchContext, state: Any, action: Any, *, store: bool = False) -> Any:
    if not ctx.evaluator_symmetry_invariant:
        return action
    transform = (
        ctx.game.transposition_action_to_canonical
        if store
        else ctx.game.transposition_action_from_canonical
    )
    return transform(state, action)


def _tt_lookup(ctx: SearchContext, key: Any | None) -> _TTEntry | None:
    control = ctx.control
    if control is None or key is None:
        return None
    entry = control.tt.get(key)
    if entry is not None:
        control.tt_hits += 1
    return entry


def _tt_store(
    ctx: SearchContext,
    key: Any | None,
    value: float,
    *,
    bound: str = "exact",
    state: Any = None,
    alpha: float | None = None,
    beta: float | None = None,
    best_action: Any | None = None,
) -> None:
    control = ctx.control
    if control is None or key is None:
        return
    if alpha is not None and beta is not None:
        # Classify against the incoming window, before any TT narrowing.
        bound = "upper" if value <= alpha else "lower" if value >= beta else "exact"
    if best_action is not None:
        best_action = _tt_action(ctx, state, best_action, store=True)
    control.tt[key] = _TTEntry(value=value, bound=bound, best_action=best_action)
    control.tt_stores += 1


def _pv_first(actions: list[Any], best_action: Any | None) -> list[Any]:
    """Move a transposition-table principal-variation action to the front."""
    if best_action is None or not actions or actions[0] == best_action:
        return actions
    try:
        index = actions.index(best_action)
    except ValueError:
        return actions
    return [actions[index], *actions[:index], *actions[index + 1 :]]
