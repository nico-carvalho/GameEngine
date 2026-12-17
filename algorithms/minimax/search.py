"""Generic Minimax and Alpha-Beta pruning search.

These algorithms work with any :class:`Game` implementation. They require
an evaluator function for non-terminal states. The evaluator signature is:

    evaluator(game, state, player_id) -> float

The returned float should be from the perspective of *player_id*, with
higher values being better. Range ``[-1, 1]`` is conventional.

Supports:

* Pure minimax (no pruning)
* Alpha-Beta pruning with full-window chance children
* Configurable search depth
* Optional move ordering for better pruning
* Multi-player games via max^n algorithm
* Chance nodes via expectimax (weighted average over outcomes)

Internal design
---------------

Every internal function previously threaded ``game, eval_fn,
move_ordering, sampling`` as four separate positional args, plus two
``lambda g, s, d, rp, ef: _inner(...)`` wrappers that had to close over
``sampling`` and ``move_ordering`` (see ``docs/archive/REFACTOR.md`` M-B / N6). That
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

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from algorithms.minimax.chance import ChanceSampling as ChanceSampling
from algorithms.minimax.chance import _select_chance_outcomes
from algorithms.minimax.control import _SearchControl as _SearchControl
from algorithms.minimax.control import _SearchCounter as _SearchCounter
from algorithms.minimax.control import _SearchTimeout as _SearchTimeout
from algorithms.minimax.control import _tick
from algorithms.minimax.transposition import _pv_first, _tt_action, _tt_key, _tt_lookup, _tt_store
from algorithms.minimax.transposition import _TTEntry as _TTEntry
from algorithms.search_result import ActionScore, SearchResult
from engine.action_policy import ActionPolicyMode, select_actions
from engine.game import Game, GameType

Evaluator = Callable[..., float]
MoveOrdering = Callable[[Game, Any, list[Any]], list[Any]]


@dataclass(frozen=True)
class SearchContext:
    """Static configuration threaded through every minimax / alphabeta call.

    Grouping these four fields into one context object replaces the
    earlier pattern of passing them as parallel parameters to every
    recursive helper — see docs/archive/REFACTOR.md M-B. ``game`` / ``eval_fn`` /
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
            "full exact list, no sparse sampling".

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
    maxn_beam_width: int = 0
    evaluator_symmetry_invariant: bool = False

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
        maxn_beam_width: int | None = None,
    ) -> SearchContext:
        """Construct a ``SearchContext`` with the framework-standard defaults.

        Centralising default resolution here means each public search
        entry (``alphabeta_search``, ``minimax_search``) no longer has
        to repeat the same three lines of ``foo or _wrap_heuristic(...)``
        boilerplate.
        """
        resolved_evaluator = evaluator or _wrap_heuristic(game)
        return cls(
            game=game,
            eval_fn=resolved_evaluator,
            move_ordering=move_ordering or game.move_ordering,
            sampling=sampling,
            counter=counter,
            control=control,
            action_policy_mode=action_policy_mode,
            evaluator_symmetry_invariant=bool(
                getattr(resolved_evaluator, "symmetry_invariant", False)
            ),
            maxn_beam_width=(
                game.recommended_maxn_beam_width() if maxn_beam_width is None else maxn_beam_width
            ),
        )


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

    native = game.heuristic_fast
    if getattr(native, "__func__", None) is Game.heuristic_fast:
        native = game.heuristic
    wrapper.symmetry_invariant = bool(getattr(native, "symmetry_invariant", False))  # type: ignore[attr-defined]
    return wrapper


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


def _unpruned_root_child_value(
    ctx: SearchContext,
    state: Any,
    depth: int,
    root_player: int,
) -> float:
    """Evaluate a root child using the game's declared reward structure."""
    game = ctx.game
    if game.num_players <= 1 or GameType.ZERO_SUM in game.game_type:
        return _minimax(ctx, state, depth, root_player)
    return _maxn(ctx, state, depth).get(root_player, 0.0)


# ---------------------------------------------------------------------------
# Expectimax (shared between minimax and alphabeta)
# ---------------------------------------------------------------------------


def _expectimax_value(
    ctx: SearchContext,
    state: Any,
    depth: int,
    root_player: int,
    inner_fn: Callable[[SearchContext, Any, int, int], float],
) -> float:
    """Compute expected value over all chance outcomes.

    Each chance ply decrements the depth budget by 1, matching the cost
    of a player ply. Without this, games with consecutive chance nodes
    (e.g. Kingdomino drawing N tiles in a row, Schotten Totten drawing
    after every PLAY) produce a combinatorial explosion: all outcomes
    are enumerated at every depth level without ever hitting the
    depth-zero cutoff.

    Exact outcomes are selected unless ``ChanceSampling.outcome_mode`` is
    explicitly set to ``"bucketed"``.

    **Sparse sampling** (optional, via ``ctx.sampling``): at chance
    nodes whose remaining depth is ``<= sampling.full_above_depth`` and
    when ``sampling.max_samples > 0``, draws ``max_samples`` outcomes
    proportional to probability and re-weights them to 1/K each.

    """
    outcomes = _select_chance_outcomes(ctx, state, depth)
    if not outcomes:
        return 0.0

    next_depth = depth - 1
    evaluated_sum = 0.0
    game = ctx.game

    for action, prob in outcomes:
        undo = game.apply_action(state, action)
        try:
            value = inner_fn(ctx, state, next_depth, root_player)
        finally:
            game.undo_action(state, undo)

        evaluated_sum += prob * value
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
    expectimax over the exact game distribution.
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
        try:
            value = _unpruned_root_child_value(ctx, state, depth - 1, player_id)
        finally:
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
    if game.is_terminal(state):
        return SearchResult(
            None,
            root_value=game.terminal_utility(state, player_id),
            metadata={
                "terminal": True,
                "value_domain": "utility",
                "root_scores_complete": True,
                "completed_depth": 0,
            },
        )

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
        try:
            value = _unpruned_root_child_value(ctx, state, depth - 1, player_id)
        finally:
            game.undo_action(state, undo)
        value = _action_adjusted_value(ctx, state, player_id, action, value)

        action_scores[action] = ActionScore(action=action, value=value, bound="exact")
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
        metadata={
            "depth": depth,
            "algo": "minimax",
            "value_domain": "utility",
            **selection.metadata,
        },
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
        try:
            if game.num_players == 1:
                value = _single_player_value(ctx, state, depth - 1, player_id)
            elif game.num_players == 2 and GameType.ZERO_SUM in game.game_type:
                value = _alphabeta_value(ctx, state, depth - 1, alpha, beta, player_id)
            else:
                values = _maxn(ctx, state, depth - 1)
                value = values.get(player_id, 0.0)
        finally:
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
    maxn_beam_width: int | None = None,
    exact_root_scores: bool = True,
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
        maxn_beam_width=maxn_beam_width,
    )
    player_id = game.current_player(state)

    if game.is_terminal(state):
        return SearchResult(
            chosen_action=None,
            root_value=game.terminal_utility(state, player_id),
            metadata={
                "terminal": True,
                "value_domain": "utility",
                "root_scores_complete": True,
                "completed_depth": 0,
                "timed_out": False,
            },
        )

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
    action_context = (
        game.action_heuristic_context(state, player_id, actions) if game.num_players == 1 else None
    )

    try:
        for action in actions:
            control.check_deadline()
            undo = game.apply_action(state, action)
            adjusted_value = None
            try:
                if game.num_players == 1:
                    value = _single_player_value(ctx, state, depth - 1, player_id)
                    adjusted_value = game.action_heuristic_from_context(
                        state,
                        player_id,
                        action,
                        value,
                        action_context,
                    )
                elif game.num_players == 2 and GameType.ZERO_SUM in game.game_type:
                    value = _alphabeta_value(
                        ctx,
                        state,
                        depth - 1,
                        float("-inf") if exact_root_scores else alpha,
                        beta,
                        player_id,
                    )
                else:
                    values = _maxn(ctx, state, depth - 1)
                    value = values.get(player_id, 0.0)
            finally:
                game.undo_action(state, undo)
            value = (
                adjusted_value
                if adjusted_value is not None
                else _action_adjusted_value(ctx, state, player_id, action, value)
            )

            action_scores[action] = ActionScore(
                action=action,
                value=value,
                bound=(
                    "upper"
                    if not exact_root_scores
                    and game.num_players == 2
                    and GameType.ZERO_SUM in game.game_type
                    and value <= alpha
                    else "exact"
                ),
            )
            if value > alpha:
                alpha = value
                best_value = value
                best_action = action
    except _SearchTimeout:
        pass
    if best_action is None and actions:
        best_action = actions[0]

    elapsed = time.perf_counter() - t0
    if game.num_players == 1:
        algo = "single_player"
        search_mode = "single_player"
    elif game.num_players == 2 and GameType.ZERO_SUM in game.game_type:
        algo = "alphabeta"
        search_mode = "alphabeta"
    else:
        algo = "maxn_beam" if ctx.maxn_beam_width > 0 else "maxn"
        search_mode = algo
    return SearchResult(
        chosen_action=best_action,
        action_scores=action_scores,
        elapsed_sec=elapsed,
        node_count=counter.nodes + 1,
        root_value=best_value if action_scores else None,
        metadata={
            "depth": depth,
            "algo": algo,
            "search_mode": search_mode,
            "maxn_beam_width": ctx.maxn_beam_width,
            "value_domain": "utility",
            "timed_out": control.timed_out,
            "completed_depth": 0 if control.timed_out else depth,
            "root_scores_complete": len(action_scores) == len(game.legal_actions(state)),
            "selected_root_scores_complete": len(action_scores) == len(actions),
            "legal_root_count": len(game.legal_actions(state)),
            "exact_root_scores": exact_root_scores,
            "chance_outcome_mode": "exact" if sampling is None else sampling.outcome_mode,
            "chance_sample_limit": None if sampling is None else sampling.max_samples,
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
    maxn_beam_width: int | None = None,
    exact_root_scores: bool = True,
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
    timed_out = False
    total_nodes = 0
    total_hits = 0
    total_stores = 0

    for depth in range(1, max_depth + 1):
        remaining = None if deadline is None else max(0.0, deadline - time.perf_counter())
        if remaining is not None and remaining <= 0.0:
            timed_out = True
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
            maxn_beam_width=maxn_beam_width,
            exact_root_scores=exact_root_scores,
        )
        total_nodes += result.node_count
        total_hits += int(result.metadata.get("tt_hits", 0))
        total_stores += int(result.metadata.get("tt_stores", 0))
        if result.chosen_action is not None and (
            not result.metadata.get("timed_out") or best is None
        ):
            best = result
        if result.metadata.get("timed_out"):
            timed_out = True
            break

    if best is None:
        best = alphabeta_root_scores(
            game,
            state,
            depth=1,
            evaluator=evaluator,
            move_ordering=move_ordering,
            sampling=sampling,
            time_limit_sec=0.0 if time_limit_sec is not None else None,
            use_transposition_table=use_transposition_table,
            action_policy_mode=action_policy_mode,
            maxn_beam_width=maxn_beam_width,
            exact_root_scores=exact_root_scores,
        )

    metadata = dict(best.metadata)
    metadata.update(
        {
            "algo": "alphabeta_iterative",
            "max_depth": max_depth,
            "completed_depth": metadata.get("completed_depth", 0),
            "timed_out": timed_out or metadata.get("timed_out", False),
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
        return cached.value

    game = ctx.game
    if game.is_terminal(state):
        value = game.terminal_utility(state, player_id)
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
    action_context = game.action_heuristic_context(state, player_id, actions)
    for action in actions:
        undo = game.apply_action(state, action)
        try:
            value = _single_player_value(ctx, state, depth - 1, player_id)
            adjusted_value = game.action_heuristic_from_context(
                state,
                player_id,
                action,
                value,
                action_context,
            )
        finally:
            game.undo_action(state, undo)
        value = (
            adjusted_value
            if adjusted_value is not None
            else _action_adjusted_value(ctx, state, player_id, action, value)
        )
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
        return game.terminal_utility(state, root_player)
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
            try:
                best = max(best, _minimax(ctx, state, depth - 1, root_player))
            finally:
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
            try:
                best = min(best, _minimax(ctx, state, depth - 1, root_player))
            finally:
                game.undo_action(state, undo)
        return best


# ---------------------------------------------------------------------------
# Internal: 2-player alpha-beta with chance node support
# ---------------------------------------------------------------------------


def _alphabeta_value(
    ctx: SearchContext,
    state: Any,
    depth: int,
    alpha: float,
    beta: float,
    root_player: int,
) -> float:
    """Dispatch by the state owner, not by assumed alternating plies.

    Several supported games have phases where the same player moves twice.
    Alternating max/min helper calls unconditionally makes those states choose
    moves for the opponent. Chance nodes can report a placeholder player, so
    preserve the parent role until the chance transition is applied.
    """
    if ctx.game.is_chance_node(state):
        role = "max" if ctx.game.current_player(state) == root_player else "min"
    else:
        role = "max" if ctx.game.current_player(state) == root_player else "min"
    if role == "max":
        return _alphabeta_max(ctx, state, depth, alpha, beta, root_player)
    return _alphabeta_min(ctx, state, depth, alpha, beta, root_player)


def _alphabeta_max(
    ctx: SearchContext,
    state: Any,
    depth: int,
    alpha: float,
    beta: float,
    root_player: int,
) -> float:
    _tick(ctx)
    alpha_original = alpha
    beta_original = beta
    key = _tt_key(ctx, state, depth, root_player, "max")
    cached = _tt_lookup(ctx, key)
    if cached is not None:
        if cached.bound == "exact":
            return cached.value
        alpha, beta = cached.tighten(alpha, beta)
        if alpha >= beta:
            return cached.value
    game = ctx.game
    if game.is_terminal(state):
        value = game.terminal_utility(state, root_player)
        _tt_store(ctx, key, value)
        return value
    if depth <= 0:
        value = ctx.eval_fn(game, state, root_player)
        _tt_store(ctx, key, value)
        return value
    if game.is_chance_node(state):

        def _inner(c: SearchContext, s: Any, d: int, rp: int) -> float:
            return _alphabeta_value(c, s, d, float("-inf"), float("inf"), rp)

        value = _expectimax_value(
            ctx,
            state,
            depth,
            root_player,
            _inner,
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
    cached_action = (
        _tt_action(ctx, state, cached.best_action)
        if cached is not None and cached.best_action is not None
        else None
    )
    actions = _pv_first(actions, cached_action)

    value = float("-inf")
    best_action = None
    for action in actions:
        undo = game.apply_action(state, action)
        try:
            child_value = _alphabeta_value(ctx, state, depth - 1, alpha, beta, root_player)
        finally:
            game.undo_action(state, undo)
        if child_value > value:
            value = child_value
            best_action = action
        if value >= beta:
            _tt_store(ctx, key, value, bound="lower", state=state, best_action=best_action)
            return value
        alpha = max(alpha, value)
    _tt_store(
        ctx,
        key,
        value,
        state=state,
        best_action=best_action,
        alpha=alpha_original,
        beta=beta_original,
    )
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
    alpha_original = alpha
    beta_original = beta
    key = _tt_key(ctx, state, depth, root_player, "min")
    cached = _tt_lookup(ctx, key)
    if cached is not None:
        if cached.bound == "exact":
            return cached.value
        alpha, beta = cached.tighten(alpha, beta)
        if alpha >= beta:
            return cached.value
    game = ctx.game
    if game.is_terminal(state):
        value = game.terminal_utility(state, root_player)
        _tt_store(ctx, key, value)
        return value
    if depth <= 0:
        value = ctx.eval_fn(game, state, root_player)
        _tt_store(ctx, key, value)
        return value
    if game.is_chance_node(state):

        def _inner(c: SearchContext, s: Any, d: int, rp: int) -> float:
            return _alphabeta_value(c, s, d, float("-inf"), float("inf"), rp)

        value = _expectimax_value(
            ctx,
            state,
            depth,
            root_player,
            _inner,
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
    cached_action = (
        _tt_action(ctx, state, cached.best_action)
        if cached is not None and cached.best_action is not None
        else None
    )
    actions = _pv_first(actions, cached_action)

    value = float("inf")
    best_action = None
    for action in actions:
        undo = game.apply_action(state, action)
        try:
            child_value = _alphabeta_value(ctx, state, depth - 1, alpha, beta, root_player)
        finally:
            game.undo_action(state, undo)
        if child_value < value:
            value = child_value
            best_action = action
        if value <= alpha:
            _tt_store(ctx, key, value, bound="upper", state=state, best_action=best_action)
            return value
        beta = min(beta, value)
    _tt_store(
        ctx,
        key,
        value,
        state=state,
        best_action=best_action,
        alpha=alpha_original,
        beta=beta_original,
    )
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
        return game.terminal_utilities(state)

    if depth <= 0:
        return {p: ctx.eval_fn(game, state, p) for p in range(game.num_players)}

    if game.is_chance_node(state):
        outcomes = _select_chance_outcomes(ctx, state, depth)
        expected: dict[int, float] = {p: 0.0 for p in range(game.num_players)}
        for action, prob in outcomes:
            undo = game.apply_action(state, action)
            try:
                child_vals = _maxn(ctx, state, depth - 1)
            finally:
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

    if ctx.maxn_beam_width > 0 and len(actions) > ctx.maxn_beam_width:
        actions = actions[: ctx.maxn_beam_width]

    best_values: dict[int, float] | None = None

    for action in actions:
        undo = game.apply_action(state, action)
        try:
            values = _maxn(ctx, state, depth - 1)
        finally:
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
