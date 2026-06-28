"""Generic Minimax and Alpha-Beta pruning search.

These algorithms work with any :class:`Game` implementation. They require
an evaluator function for non-terminal states. The evaluator signature is:

    evaluator(game, state, player_id) -> float

The returned float should be from the perspective of *player_id*, with
higher values being better. Range ``[-1, 1]`` is conventional.

Supports:

* Pure minimax (no pruning)
* Alpha-Beta pruning + Star1 pruning at chance nodes
* Configurable search depth
* Optional move ordering for better pruning
* Multi-player games via max^n algorithm
* Chance nodes via expectimax (weighted average over outcomes)

Internal design
---------------

Every internal function previously threaded ``game, eval_fn,
move_ordering, sampling`` as four separate positional args, plus two
``lambda g, s, d, rp, ef: _inner(...)`` wrappers that had to close over
``sampling`` and ``move_ordering`` (see ``REFACTOR.md`` M-B / N6). That
"viral parameter" pattern doubled the signature noise of every recursive
call and made it very easy to drop a new parameter at one call site.

They now share a single :class:`SearchContext` dataclass. Recursion
still threads the things that *change* (``state`` mutates in place,
``depth`` decrements, ``alpha / beta`` narrow, ``root_player`` is
constant inside a search but different between searches), but static
config lives on ``ctx``. Adding a future parameter (transposition table,
killer-move store) is now a single dataclass field.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from algorithms.constants import (
    HEURISTIC_VALUE_MAX,
    HEURISTIC_VALUE_MIN,
    STAR1_PROB_EPS,
)
from algorithms.search_result import ActionScore, SearchResult
from engine.action_policy import ActionPolicyMode, select_actions
from engine.game import Game

Evaluator = Callable[..., float]
MoveOrdering = Callable[[Game, Any, list[Any]], list[Any]]


class ChanceSampling:
    """Progressive chance-node sampling configuration.

    Combines two complementary speedups for expectimax / MCTS chance nodes:

    1. **Bucketing** (exact-ish): uses ``game.chance_outcomes_bucketed``
       when available. Equivalent outcomes are merged into one bucket
       representative with aggregate probability. Loses information only
       along the bucketed axis, which per-game overrides have declared
       irrelevant to leaf evaluation.

    2. **Sparse sampling** (Kearns & Mansour, 2002): at chance nodes
       deeper than ``full_above_depth``, randomly keep only
       ``max_samples`` outcomes, re-weighted by their original
       probabilities (Monte-Carlo estimate of the expectation). This is
       an *approximation* — same root state may yield different values
       across runs — but tuning ``max_samples`` + a fixed ``seed`` gives
       a controllable speed/quality trade-off.

    Progressive behaviour: chance nodes near the root (shallow search
    depth remaining) are expanded fully (bucketed list, no sampling);
    deeper nodes shrink to ``max_samples``. This mirrors real engines:
    the marginal value of the 48th outcome at the leaves is tiny, while
    at the root it drives the whole decision.

    Defaults (``ChanceSampling()`` with no args) mean "full bucketed
    list, no sampling" — exact under the bucketing contract.
    """

    __slots__ = ("max_samples", "full_above_depth", "seed", "_rng")

    def __init__(
        self,
        max_samples: int | None = None,
        full_above_depth: int = 2,
        seed: int | None = None,
    ) -> None:
        self.max_samples = max_samples
        self.full_above_depth = full_above_depth
        self.seed = seed
        self._rng = random.Random(seed)

    def should_sample(self, depth: int) -> bool:
        """True when sparse subsampling should run at this remaining depth.

        Renamed from ``sparse`` (REFACTOR.md N1): the old name read like
        a boolean property rather than a decision predicate, and was
        easy to confuse with "returns a sparse list". ``sparse`` is
        kept as a thin alias for backward compatibility.
        """
        return (
            self.max_samples is not None and self.max_samples > 0 and depth <= self.full_above_depth
        )

    def subsample(self, outcomes: list[tuple[Any, float]]) -> list[tuple[Any, float]]:
        """Re-sample ``outcomes`` down to ``max_samples`` entries, re-weighted.

        Renamed from ``sample`` (REFACTOR.md N2): the old name collided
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


# ---------------------------------------------------------------------------
# Search context
# ---------------------------------------------------------------------------


@dataclass
class _SearchCounter:
    nodes: int = 0

    def bump(self) -> None:
        self.nodes += 1


@dataclass
class _SearchControl:
    """Mutable search control for deadlines and exact transposition caching."""

    deadline: float | None = None
    timed_out: bool = False
    cache_enabled: bool = False
    tt_hits: int = 0
    tt_stores: int = 0
    tt: dict[Any, float] = field(default_factory=dict)

    def check_deadline(self) -> None:
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            self.timed_out = True
            raise _SearchTimeout


class _SearchTimeout(Exception):
    """Internal non-error used to return the last completed iterative result."""

    pass


@dataclass(frozen=True)
class SearchContext:
    """Static configuration threaded through every minimax / alphabeta call.

    Grouping these four fields into one context object replaces the
    earlier pattern of passing them as parallel parameters to every
    recursive helper — see REFACTOR.md M-B. ``game`` / ``eval_fn`` /
    ``move_ordering`` / ``sampling`` do not change during a single
    ``alphabeta_search`` invocation, so they belong on the context, not
    in every signature.

    Attributes:
        game: The game rules to search against.
        eval_fn: Heuristic evaluator ``(game, state, player_id) -> float``.
            Defaults via :func:`_wrap_heuristic` to
            ``game.heuristic_fast`` — the search-optimised ABC hook.
        move_ordering: Action-ordering hook. Defaults to the
            ``Game.move_ordering`` staticmethod (identity by default,
            overridden per-game for better alpha-beta pruning).
        sampling: Optional :class:`ChanceSampling` config. ``None`` means
            "full bucketed list, no sparse sampling".

    Use :meth:`build` to construct a context with the canonical defaults
    applied; direct construction is fine when all fields are explicit.
    """

    game: Game
    eval_fn: Evaluator
    move_ordering: MoveOrdering
    sampling: ChanceSampling | None = None
    counter: _SearchCounter | None = None
    control: _SearchControl | None = None
    action_policy_mode: str = ActionPolicyMode.RULES

    @classmethod
    def build(
        cls,
        game: Game,
        evaluator: Evaluator | None = None,
        move_ordering: MoveOrdering | None = None,
        sampling: ChanceSampling | None = None,
        counter: _SearchCounter | None = None,
        control: _SearchControl | None = None,
        action_policy_mode: str = ActionPolicyMode.RULES,
    ) -> SearchContext:
        """Construct a ``SearchContext`` with the framework-standard defaults.

        Centralising default resolution here means each public search
        entry (``alphabeta_search``, ``minimax_search``) no longer has
        to repeat the same three lines of ``foo or _wrap_heuristic(...)``
        boilerplate.
        """
        return cls(
            game=game,
            eval_fn=evaluator or _wrap_heuristic(game),
            move_ordering=move_ordering or game.move_ordering,
            sampling=sampling,
            counter=counter,
            control=control,
            action_policy_mode=action_policy_mode,
        )


# ---------------------------------------------------------------------------
# Chance-outcome selection + heuristic wrapper
# ---------------------------------------------------------------------------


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
    outcomes = ctx.game.chance_outcomes_bucketed(state)
    sampling = ctx.sampling
    if sampling is not None and sampling.should_sample(depth):
        outcomes = sampling.subsample(outcomes)
    return outcomes


def _wrap_heuristic(game: Game) -> Evaluator:
    """Wrap ``game.heuristic_fast`` into the evaluator signature.

    Tree search evaluates 10 000s – 100 000s of leaves per decision, so
    any per-leaf cost dominates the wall time. The ``Game`` ABC exposes
    ``heuristic_fast`` as a first-class hook (defaulting to
    ``heuristic``) — games that can afford to drop expensive terms
    (e.g. Schotten Totten's ``_virtual_claimables``) override it. This
    function wraps that bound method into the
    ``evaluator(game, state, player_id)`` shape the search helpers
    expect.

    Callers that need the full-quality heuristic (GA tuning, single-shot
    root evaluation) can still force it by passing
    ``evaluator=lambda g, s, p: g.heuristic(s, p)``.
    """

    def wrapper(g: Game, state: Any, player_id: int) -> float:
        return g.heuristic_fast(state, player_id)

    return wrapper


def _tick(ctx: SearchContext) -> None:
    if ctx.counter is not None:
        ctx.counter.bump()
    if ctx.control is not None:
        ctx.control.check_deadline()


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
    state_key = ctx.game.state_key(state)
    if state_key is None:
        return None
    return (state_key, depth, root_player, node_kind)


def _tt_lookup(ctx: SearchContext, key: Any | None) -> float | None:
    control = ctx.control
    if control is None or key is None:
        return None
    value = control.tt.get(key)
    if value is not None:
        control.tt_hits += 1
    return value


def _tt_store(ctx: SearchContext, key: Any | None, value: float) -> None:
    control = ctx.control
    if control is None or key is None:
        return
    control.tt[key] = value
    control.tt_stores += 1


def _action_adjusted_value(
    ctx: SearchContext,
    state: Any,
    player_id: int,
    action: Any,
    value_after_action: float,
) -> float:
    return ctx.game.action_heuristic(
        state,
        player_id,
        action,
        value_after_action,
    )


# ---------------------------------------------------------------------------
# Expectimax (shared between minimax and alphabeta)
# ---------------------------------------------------------------------------


def _expectimax_value(
    ctx: SearchContext,
    state: Any,
    depth: int,
    root_player: int,
    inner_fn: Callable[[SearchContext, Any, int, int], float],
    alpha: float | None = None,
    beta: float | None = None,
    v_min: float = HEURISTIC_VALUE_MIN,
    v_max: float = HEURISTIC_VALUE_MAX,
) -> float:
    """Compute expected value over all chance outcomes.

    Each chance ply decrements the depth budget by 1, matching the cost
    of a player ply. Without this, games with consecutive chance nodes
    (e.g. Kingdomino drawing N tiles in a row, Schotten Totten drawing
    after every PLAY) produce a combinatorial explosion: all outcomes
    are enumerated at every depth level without ever hitting the
    depth-zero cutoff.

    **Chance-outcome bucketing** is applied inside
    :func:`_select_chance_outcomes`: the game's
    ``chance_outcomes_bucketed`` hook is used for all stochastic games
    (default implementation forwards to ``chance_outcomes``).

    **Sparse sampling** (optional, via ``ctx.sampling``): at chance
    nodes whose remaining depth is ``<= sampling.full_above_depth`` and
    when ``sampling.max_samples > 0``, draws ``max_samples`` outcomes
    proportional to probability and re-weights them to 1/K each.

    **Star1 pruning** (when *alpha* and *beta* are provided): after
    evaluating each chance outcome, computes pessimistic / optimistic
    bounds on the final expected value. If these bounds prove the
    value cannot affect the parent's alpha-beta decision, the remaining
    outcomes are skipped.
    """
    outcomes = _select_chance_outcomes(ctx, state, depth)
    if not outcomes:
        return 0.0

    next_depth = depth - 1
    # Normalise Optional[float] alpha/beta to non-Optional floats at this
    # boundary (T1 in REFACTOR.md). Callers that don't want Star1 pruning
    # pass both as None; we collapse to two sentinel bounds that never
    # trigger the pruning branches. This removes the `# type: ignore[operator]`
    # comparisons below at zero runtime cost.
    use_star1 = alpha is not None and beta is not None
    alpha_f: float = alpha if alpha is not None else float("-inf")
    beta_f: float = beta if beta is not None else float("inf")
    evaluated_sum = 0.0
    remaining_prob = sum(p for _, p in outcomes)
    game = ctx.game

    for action, prob in outcomes:
        undo = game.apply_action(state, action)
        value = inner_fn(ctx, state, next_depth, root_player)
        game.undo_action(state, undo)

        evaluated_sum += prob * value
        remaining_prob -= prob

        if use_star1 and remaining_prob > STAR1_PROB_EPS:
            optimistic = evaluated_sum + remaining_prob * v_max
            if optimistic <= alpha_f:
                return optimistic
            pessimistic = evaluated_sum + remaining_prob * v_min
            if pessimistic >= beta_f:
                return pessimistic

    return evaluated_sum


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def minimax_search(
    game: Game,
    state: Any,
    depth: int,
    evaluator: Evaluator | None = None,
    sampling: ChanceSampling | None = None,
    action_policy_mode: str = ActionPolicyMode.RULES,
) -> Any | None:
    """Minimax search without pruning. Returns the best action.

    ``sampling`` enables chance-node bucketing + progressive sparse
    sampling — see :class:`ChanceSampling`. ``None`` = full-fidelity
    expectimax (with bucketing auto-detected from the game).
    """
    ctx = SearchContext.build(
        game,
        evaluator=evaluator,
        sampling=sampling,
        action_policy_mode=action_policy_mode,
    )
    player_id = game.current_player(state)

    best_action = None
    best_value = float("-inf")

    selection = select_actions(
        game,
        state,
        player_id=player_id,
        mode=ctx.action_policy_mode,
    )
    actions = selection.actions

    for action in actions:
        undo = game.apply_action(state, action)
        value = _minimax(ctx, state, depth - 1, player_id)
        game.undo_action(state, undo)
        value = _action_adjusted_value(ctx, state, player_id, action, value)

        if value > best_value:
            best_value = value
            best_action = action

    return best_action


def minimax_root_scores(
    game: Game,
    state: Any,
    depth: int,
    evaluator: Evaluator | None = None,
    sampling: ChanceSampling | None = None,
    action_policy_mode: str = ActionPolicyMode.RULES,
) -> SearchResult:
    """Run minimax and return root action values.

    Existing callers should keep using :func:`minimax_search` when they
    only need an action. This richer form feeds diagnostics and future
    search-imitation data generation.
    """
    t0 = time.perf_counter()
    counter = _SearchCounter()
    ctx = SearchContext.build(
        game,
        evaluator=evaluator,
        sampling=sampling,
        counter=counter,
        action_policy_mode=action_policy_mode,
    )
    player_id = game.current_player(state)

    best_action = None
    best_value = float("-inf")
    action_scores: dict[Any, ActionScore] = {}

    selection = select_actions(
        game,
        state,
        player_id=player_id,
        mode=ctx.action_policy_mode,
    )
    actions = selection.actions
    for action in actions:
        undo = game.apply_action(state, action)
        value = _minimax(ctx, state, depth - 1, player_id)
        game.undo_action(state, undo)
        value = _action_adjusted_value(ctx, state, player_id, action, value)

        action_scores[action] = ActionScore(action=action, value=value)
        if value > best_value:
            best_value = value
            best_action = action

    elapsed = time.perf_counter() - t0
    return SearchResult(
        chosen_action=best_action,
        action_scores=action_scores,
        elapsed_sec=elapsed,
        node_count=counter.nodes + 1,
        root_value=best_value if best_action is not None else None,
        metadata={"depth": depth, "algo": "minimax", **selection.metadata},
    )


def alphabeta_search(
    game: Game,
    state: Any,
    depth: int,
    evaluator: Evaluator | None = None,
    move_ordering: MoveOrdering | None = None,
    sampling: ChanceSampling | None = None,
    action_policy_mode: str = ActionPolicyMode.RULES,
) -> Any | None:
    """Alpha-Beta pruning search. Returns the best action.

    Args:
        game: The game rules.
        state: Current game state.
        depth: Maximum search depth.
        evaluator: Heuristic evaluator(game, state, player_id) -> float.
            ``None`` uses ``game.heuristic_fast``.
        move_ordering: Action-ordering callable ``(game, state, actions)``.
            ``None`` uses ``game.move_ordering`` (identity by default,
            overridden per-game).
        sampling: Optional :class:`ChanceSampling` config for bucketing
            + progressive sparse sampling at chance nodes.
    """
    ctx = SearchContext.build(
        game,
        evaluator=evaluator,
        move_ordering=move_ordering,
        sampling=sampling,
        action_policy_mode=action_policy_mode,
    )
    player_id = game.current_player(state)

    best_action = None
    alpha = float("-inf")
    beta = float("inf")

    selection = select_actions(
        game,
        state,
        player_id=player_id,
        mode=ctx.action_policy_mode,
    )
    actions = selection.actions
    actions = ctx.move_ordering(game, state, actions)

    for action in actions:
        undo = game.apply_action(state, action)
        if game.num_players == 1:
            value = _single_player_value(ctx, state, depth - 1, player_id)
        elif game.num_players == 2:
            value = _alphabeta_min(ctx, state, depth - 1, alpha, beta, player_id)
        else:
            values = _maxn(ctx, state, depth - 1)
            value = values.get(player_id, 0.0)
        game.undo_action(state, undo)
        value = _action_adjusted_value(ctx, state, player_id, action, value)

        if value > alpha:
            alpha = value
            best_action = action

    return best_action


def alphabeta_root_scores(
    game: Game,
    state: Any,
    depth: int,
    evaluator: Evaluator | None = None,
    move_ordering: MoveOrdering | None = None,
    sampling: ChanceSampling | None = None,
    time_limit_sec: float | None = None,
    use_transposition_table: bool = False,
    action_policy_mode: str = ActionPolicyMode.RULES,
) -> SearchResult:
    """Run alpha-beta and return a value for every legal root action."""
    t0 = time.perf_counter()
    counter = _SearchCounter()
    control = _SearchControl(
        deadline=(t0 + time_limit_sec) if time_limit_sec is not None else None,
        cache_enabled=use_transposition_table,
    )
    ctx = SearchContext.build(
        game,
        evaluator=evaluator,
        move_ordering=move_ordering,
        sampling=sampling,
        counter=counter,
        control=control,
        action_policy_mode=action_policy_mode,
    )
    player_id = game.current_player(state)

    best_action = None
    alpha = float("-inf")
    beta = float("inf")
    best_value = float("-inf")
    action_scores: dict[Any, ActionScore] = {}

    selection = select_actions(
        game,
        state,
        player_id=player_id,
        mode=ctx.action_policy_mode,
    )
    actions = selection.actions
    actions = ctx.move_ordering(game, state, actions)

    try:
        for action in actions:
            control.check_deadline()
            undo = game.apply_action(state, action)
            try:
                if game.num_players == 1:
                    value = _single_player_value(ctx, state, depth - 1, player_id)
                elif game.num_players == 2:
                    value = _alphabeta_min(ctx, state, depth - 1, alpha, beta, player_id)
                else:
                    values = _maxn(ctx, state, depth - 1)
                    value = values.get(player_id, 0.0)
            finally:
                game.undo_action(state, undo)
            value = _action_adjusted_value(ctx, state, player_id, action, value)

            action_scores[action] = ActionScore(action=action, value=value)
            if value > alpha:
                alpha = value
                best_value = value
                best_action = action
    except _SearchTimeout:
        pass
    if best_action is None and actions:
        best_action = actions[0]

    elapsed = time.perf_counter() - t0
    return SearchResult(
        chosen_action=best_action,
        action_scores=action_scores,
        elapsed_sec=elapsed,
        node_count=counter.nodes + 1,
        root_value=best_value if best_action is not None else None,
        metadata={
            "depth": depth,
            "algo": "single_player" if game.num_players == 1 else "alphabeta",
            "timed_out": control.timed_out,
            "tt_hits": control.tt_hits,
            "tt_stores": control.tt_stores,
            **selection.metadata,
        },
    )


def alphabeta_iterative_deepening(
    game: Game,
    state: Any,
    max_depth: int,
    evaluator: Evaluator | None = None,
    move_ordering: MoveOrdering | None = None,
    sampling: ChanceSampling | None = None,
    time_limit_sec: float | None = None,
    use_transposition_table: bool = True,
    action_policy_mode: str = ActionPolicyMode.RULES,
) -> SearchResult:
    """Run depth 1..N and return the deepest fully useful root result.

    The API is intentionally conservative: if a deeper pass times out
    before producing a chosen action, the previous completed result is
    returned. If a timeout happens after producing partial root scores,
    that partial result is returned only when no earlier result exists.
    """
    t0 = time.perf_counter()
    deadline = (t0 + time_limit_sec) if time_limit_sec is not None else None
    best: SearchResult | None = None
    total_nodes = 0
    total_hits = 0
    total_stores = 0

    for depth in range(1, max_depth + 1):
        remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
        if remaining is not None and remaining <= 0.0:
            break
        result = alphabeta_root_scores(
            game,
            state,
            depth=depth,
            evaluator=evaluator,
            move_ordering=move_ordering,
            sampling=sampling,
            time_limit_sec=remaining,
            use_transposition_table=use_transposition_table,
            action_policy_mode=action_policy_mode,
        )
        total_nodes += result.node_count
        total_hits += int(result.metadata.get("tt_hits", 0))
        total_stores += int(result.metadata.get("tt_stores", 0))
        if result.chosen_action is not None and (
            not result.metadata.get("timed_out") or best is None
        ):
            best = result
        if result.metadata.get("timed_out"):
            break

    if best is None:
        best = alphabeta_root_scores(
            game,
            state,
            depth=1,
            evaluator=evaluator,
            move_ordering=move_ordering,
            sampling=sampling,
            time_limit_sec=0.001 if time_limit_sec is not None else None,
            use_transposition_table=use_transposition_table,
            action_policy_mode=action_policy_mode,
        )

    metadata = dict(best.metadata)
    metadata.update(
        {
            "algo": "alphabeta_iterative",
            "max_depth": max_depth,
            "completed_depth": metadata.get("depth", 0),
            "total_node_count": total_nodes or best.node_count,
            "tt_hits": total_hits,
            "tt_stores": total_stores,
        }
    )
    return SearchResult(
        chosen_action=best.chosen_action,
        action_scores=best.action_scores,
        elapsed_sec=time.perf_counter() - t0,
        node_count=total_nodes or best.node_count,
        simulation_count=best.simulation_count,
        root_value=best.root_value,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Internal: single-player scalar search with chance node support
# ---------------------------------------------------------------------------


def _single_player_value(
    ctx: SearchContext,
    state: Any,
    depth: int,
    player_id: int,
) -> float:
    """Scalar search for one-player games.

    This is equivalent to MaxN for one player, but avoids allocating a
    one-entry reward dict at every node and can use the exact local
    transposition table through the same ``_SearchControl`` path as
    alpha-beta.
    """
    _tick(ctx)
    key = _tt_key(ctx, state, depth, player_id, "single")
    cached = _tt_lookup(ctx, key)
    if cached is not None:
        return cached

    game = ctx.game
    if game.is_terminal(state):
        value = game.rewards(state).get(player_id, 0.0)
        _tt_store(ctx, key, value)
        return value
    if depth <= 0:
        value = ctx.eval_fn(game, state, player_id)
        _tt_store(ctx, key, value)
        return value
    if game.is_chance_node(state):
        value = _expectimax_value(ctx, state, depth, player_id, _single_player_value)
        _tt_store(ctx, key, value)
        return value

    actions = select_actions(
        game,
        state,
        player_id=player_id,
        mode=ctx.action_policy_mode,
    ).actions
    if not actions:
        value = ctx.eval_fn(game, state, player_id)
        _tt_store(ctx, key, value)
        return value
    actions = ctx.move_ordering(game, state, actions)

    best_value = float("-inf")
    for action in actions:
        undo = game.apply_action(state, action)
        value = _single_player_value(ctx, state, depth - 1, player_id)
        game.undo_action(state, undo)
        value = _action_adjusted_value(ctx, state, player_id, action, value)
        if value > best_value:
            best_value = value

    _tt_store(ctx, key, best_value)
    return best_value


# ---------------------------------------------------------------------------
# Internal: 2-player minimax with chance node support
# ---------------------------------------------------------------------------


def _minimax(
    ctx: SearchContext,
    state: Any,
    depth: int,
    root_player: int,
) -> float:
    _tick(ctx)
    game = ctx.game
    if game.is_terminal(state):
        return game.rewards(state).get(root_player, 0.0)
    if depth <= 0:
        return ctx.eval_fn(game, state, root_player)
    if game.is_chance_node(state):
        return _expectimax_value(ctx, state, depth, root_player, _minimax)

    current = game.current_player(state)
    is_maximizing = current == root_player

    if is_maximizing:
        best = float("-inf")
        for action in select_actions(
            game,
            state,
            player_id=current,
            mode=ctx.action_policy_mode,
        ).actions:
            undo = game.apply_action(state, action)
            best = max(best, _minimax(ctx, state, depth - 1, root_player))
            game.undo_action(state, undo)
        return best
    else:
        best = float("inf")
        for action in select_actions(
            game,
            state,
            player_id=current,
            mode=ctx.action_policy_mode,
        ).actions:
            undo = game.apply_action(state, action)
            best = min(best, _minimax(ctx, state, depth - 1, root_player))
            game.undo_action(state, undo)
        return best


# ---------------------------------------------------------------------------
# Internal: 2-player alpha-beta with chance node support
# ---------------------------------------------------------------------------


def _alphabeta_max(
    ctx: SearchContext,
    state: Any,
    depth: int,
    alpha: float,
    beta: float,
    root_player: int,
) -> float:
    _tick(ctx)
    key = _tt_key(ctx, state, depth, root_player, "max")
    cached = _tt_lookup(ctx, key)
    if cached is not None:
        return cached
    game = ctx.game
    if game.is_terminal(state):
        value = game.rewards(state).get(root_player, 0.0)
        _tt_store(ctx, key, value)
        return value
    if depth <= 0:
        value = ctx.eval_fn(game, state, root_player)
        _tt_store(ctx, key, value)
        return value
    if game.is_chance_node(state):
        # Star1 pruning needs ``alpha`` / ``beta`` visible inside the
        # inner callback; a small closure is the cleanest way to keep
        # them in scope without promoting them to ctx fields (they
        # mutate along this path but not for sibling subtrees).
        def _inner(c: SearchContext, s: Any, d: int, rp: int) -> float:
            return _alphabeta_max(c, s, d, alpha, beta, rp)

        value = _expectimax_value(
            ctx,
            state,
            depth,
            root_player,
            _inner,
            alpha=alpha,
            beta=beta,
        )
        return value

    actions = select_actions(
        game,
        state,
        mode=ctx.action_policy_mode,
    ).actions
    if not actions:
        value = ctx.eval_fn(game, state, root_player)
        _tt_store(ctx, key, value)
        return value
    actions = ctx.move_ordering(game, state, actions)

    value = float("-inf")
    for action in actions:
        undo = game.apply_action(state, action)
        value = max(value, _alphabeta_min(ctx, state, depth - 1, alpha, beta, root_player))
        game.undo_action(state, undo)
        if value >= beta:
            return value
        alpha = max(alpha, value)
    _tt_store(ctx, key, value)
    return value


def _alphabeta_min(
    ctx: SearchContext,
    state: Any,
    depth: int,
    alpha: float,
    beta: float,
    root_player: int,
) -> float:
    _tick(ctx)
    key = _tt_key(ctx, state, depth, root_player, "min")
    cached = _tt_lookup(ctx, key)
    if cached is not None:
        return cached
    game = ctx.game
    if game.is_terminal(state):
        value = game.rewards(state).get(root_player, 0.0)
        _tt_store(ctx, key, value)
        return value
    if depth <= 0:
        value = ctx.eval_fn(game, state, root_player)
        _tt_store(ctx, key, value)
        return value
    if game.is_chance_node(state):

        def _inner(c: SearchContext, s: Any, d: int, rp: int) -> float:
            return _alphabeta_min(c, s, d, alpha, beta, rp)

        value = _expectimax_value(
            ctx,
            state,
            depth,
            root_player,
            _inner,
            alpha=alpha,
            beta=beta,
        )
        return value

    actions = select_actions(
        game,
        state,
        mode=ctx.action_policy_mode,
    ).actions
    if not actions:
        value = ctx.eval_fn(game, state, root_player)
        _tt_store(ctx, key, value)
        return value
    actions = ctx.move_ordering(game, state, actions)

    value = float("inf")
    for action in actions:
        undo = game.apply_action(state, action)
        value = min(value, _alphabeta_max(ctx, state, depth - 1, alpha, beta, root_player))
        game.undo_action(state, undo)
        if value <= alpha:
            return value
        beta = min(beta, value)
    _tt_store(ctx, key, value)
    return value


# ---------------------------------------------------------------------------
# Internal: N-player max^n with chance node support
# ---------------------------------------------------------------------------


def _maxn(
    ctx: SearchContext,
    state: Any,
    depth: int,
) -> dict[int, float]:
    """Max^n algorithm for multiplayer games."""
    _tick(ctx)
    game = ctx.game
    if game.is_terminal(state):
        return game.rewards(state)

    if depth <= 0:
        return {p: ctx.eval_fn(game, state, p) for p in range(game.num_players)}

    if game.is_chance_node(state):
        outcomes = _select_chance_outcomes(ctx, state, depth)
        expected: dict[int, float] = {p: 0.0 for p in range(game.num_players)}
        for action, prob in outcomes:
            undo = game.apply_action(state, action)
            child_vals = _maxn(ctx, state, depth - 1)
            game.undo_action(state, undo)
            for p in expected:
                expected[p] += prob * child_vals.get(p, 0.0)
        return expected

    current = game.current_player(state)
    actions = select_actions(
        game,
        state,
        player_id=current,
        mode=ctx.action_policy_mode,
    ).actions
    if not actions:
        return {p: ctx.eval_fn(game, state, p) for p in range(game.num_players)}
    actions = ctx.move_ordering(game, state, actions)

    best_values: dict[int, float] | None = None

    for action in actions:
        undo = game.apply_action(state, action)
        values = _maxn(ctx, state, depth - 1)
        game.undo_action(state, undo)
        current_value = _action_adjusted_value(
            ctx,
            state,
            current,
            action,
            values.get(current, 0.0),
        )
        if current_value != values.get(current, 0.0):
            values = dict(values)
            values[current] = current_value

        if best_values is None or current_value > best_values.get(current, 0.0):
            best_values = values

    return best_values or {p: 0.0 for p in range(game.num_players)}
