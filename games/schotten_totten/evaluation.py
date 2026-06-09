"""
Heuristic evaluation functions for Schotten Totten.

Provides a multi-component weighted evaluation from the original
implementation, refactored as a pluggable evaluator for the framework.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from engine.game import Game
from games.schotten_totten.cards import (
    CARDS_PER_SIDE,
    CombinationRank,
    append_card_tuple_to_key,
    combination_power,
)
from games.schotten_totten.state import (
    NUM_FRONTIERS,
    SchottenTottenState,
)

DEFAULT_WEIGHTS: Dict[str, float] = {
    # May 2026 v6 promotion from configs/schotten_totten/heuristic/latest.json.
    # Kept as code defaults because AlphaBeta and truncated search leaves use
    # game.heuristic_fast/search_leaf_rewards, not config-backed HeuristicAgent.
    "claimed_frontiers": 0.025567,
    "winning_paths": 0.0,
    "imminent_threats": 0.035503,
    "combination_potential": 0.631634,
    "board_pressure": 0.254611,
    "virtual_claimables": 0.481376,
    "hand_quality": 0.106728,
    "threat_max": 0.467780,
    "dead_card_awareness": 0.075308,
    "tempo": 0.028594,
    "color_diversity": 0.076402,
}

def evaluate(
    game: Game,
    state: Any,
    player_id: int,
    weights: Dict[str, float] | None = None,
    skip_virtual_claimables: bool = False,
) -> float:
    """Evaluate a Schotten Totten state for *player_id*.

    Returns a float in [-1, 1]. Works as an evaluator for the generic
    minimax/alphabeta search.

    Historical note on ``skip_virtual_claimables``:
      Previously ``_virtual_claimables`` enumerated combinations of the
      unrevealed pool (O(C(n, k)) with n up to 50) and dominated heuristic
      cost. The new implementation (see ``_virtual_claimables`` below) is
      O(n) and cheap to evaluate every leaf; the flag is kept for
      backwards compatibility and ablation studies only. It defaults to
      False — tree search should use the full heuristic.
    """
    s: SchottenTottenState = state
    if s.is_over:
        if s.winner == player_id:
            return 1.0
        elif s.winner == -1:
            return 0.0
        else:
            return -1.0

    w = weights or DEFAULT_WEIGHTS
    opp = 1 - player_id

    score = (
        w.get("claimed_frontiers", 0) * _claimed_frontiers(s, player_id, opp)
        + w.get("winning_paths", 0) * _winning_paths(s, player_id, opp)
        + w.get("imminent_threats", 0) * _imminent_threats(s, player_id, opp)
        + w.get("combination_potential", 0) * _combination_potential(s, player_id, opp)
        + w.get("board_pressure", 0) * _board_pressure(s, player_id, opp)
    )
    if not skip_virtual_claimables:
        score += w.get("virtual_claimables", 0) * _virtual_claimables(s, player_id, opp)

    # Optional new terms — weights default to 0.0. Computed only if their
    # weight is non-zero so the fast path stays free for the GA-tuned
    # default config (all zero weights currently).
    if w.get("hand_quality", 0):
        score += w["hand_quality"] * _hand_quality(s, player_id, opp)
    if w.get("threat_max", 0):
        score += w["threat_max"] * _threat_max(s, player_id, opp)
    if w.get("dead_card_awareness", 0):
        score += w["dead_card_awareness"] * _dead_card_awareness(s, player_id, opp)
    if w.get("tempo", 0):
        score += w["tempo"] * _tempo(s, player_id, opp)
    if w.get("color_diversity", 0):
        score += w["color_diversity"] * _color_diversity(s, player_id, opp)

    return max(-1.0, min(1.0, score))


def evaluate_fast(
    game: Game,
    state: Any,
    player_id: int,
    weights: Dict[str, float] | None = None,
) -> float:
    """Fast heuristic for tree-search leaves — skips ``_virtual_claimables``.

    The graded Option-A ``_virtual_claimables`` is O(n) in theory, but in
    practice carries a ~120 µs/call Python constant factor (pool
    allocation + per-rank upper-bound probes). At AlphaBeta depth=3 on
    Schotten Totten that accounts for >60 % of total wall time while
    contributing only 0.05 × signal.

    ``evaluate_fast`` is the search-leaf variant: it drops the virtual
    claim term but keeps every other component. This matches the
    pre-April-26 ``heuristic_fast`` behaviour that was measured at 5×
    faster on depth-3 games (PROFILER.md, session 2, fix AB-ST-HEUR).

    The full ``evaluate`` is still used by the root HeuristicAgent and
    by the GA tuner (``cli.tune_heuristic``) where claim-aware signal
    matters and leaf volume is low.
    """
    return evaluate(
        game, state, player_id, weights=weights, skip_virtual_claimables=True
    )


# ---------------------------------------------------------------------------
# Component functions (all return values normalized roughly to [-1, 1])
# ---------------------------------------------------------------------------

def _claimed_frontiers(
    s: SchottenTottenState, pid: int, opp: int
) -> float:
    p = sum(1 for f in s.frontiers if f.claimed_by == pid)
    o = sum(1 for f in s.frontiers if f.claimed_by == opp)
    return (p - o) / NUM_FRONTIERS


def _winning_paths(
    s: SchottenTottenState, pid: int, opp: int
) -> float:
    """Count 3-adjacent frontier windows still open for each player."""
    pp = op = 0
    for i in range(NUM_FRONTIERS - 2):
        p_ok = o_ok = True
        for j in range(3):
            cb = s.frontiers[i + j].claimed_by
            if cb == opp:
                p_ok = False
            if cb == pid:
                o_ok = False
        pp += p_ok
        op += o_ok
    denom = NUM_FRONTIERS - 2
    return (pp - op) / denom if denom else 0.0


def _imminent_threats(
    s: SchottenTottenState, pid: int, opp: int
) -> float:
    """Windows where a player has 2/3 adjacent claimed."""
    pt = ot = 0
    for i in range(NUM_FRONTIERS - 2):
        pc = oc = 0
        p_ok = o_ok = True
        for j in range(3):
            cb = s.frontiers[i + j].claimed_by
            if cb == pid:
                pc += 1
            elif cb == opp:
                oc += 1
            if cb == opp:
                p_ok = False
            if cb == pid:
                o_ok = False
        if p_ok and pc == 2:
            pt += 1
        if o_ok and oc == 2:
            ot += 1
    denom = NUM_FRONTIERS - 2
    return (pt - ot) / denom if denom else 0.0


@lru_cache(maxsize=2048)
def _card_synergy(key: Tuple[Tuple[int, str], ...]) -> float:
    """Score the synergy of 0-3 cards on a frontier side."""
    n = len(key)
    if n == 0:
        return 0.0
    if n == 1:
        return 0.1

    if n == CARDS_PER_SIDE:
        power, csum = combination_power(key)
        max_pts = int(CombinationRank.STRAIGHT_FLUSH) * 100 + 27
        raw = power * 100 + csum
        return (raw / max_pts) * 2.0

    # 2-card synergy
    v0, c0 = key[0]
    v1, c1 = key[1]
    same_val = v0 == v1
    same_col = c0 == c1
    gap = abs(v0 - v1)

    if same_val:
        return 1.5
    if same_col and gap <= 2:
        return 1.0
    if same_col:
        return 0.7
    if gap <= 1:
        return 0.3
    return 0.15


@lru_cache(maxsize=8192)
def _card_synergy_after_add(
    key: Tuple[Tuple[int, str], ...],
    card_key: Tuple[int, str],
) -> float:
    """Cached synergy after hypothetically adding one public/own card."""

    return _card_synergy(append_card_tuple_to_key(key, card_key))


def _combination_potential(
    s: SchottenTottenState, pid: int, opp: int
) -> float:
    pp = op = 0.0
    unclaimed = 0
    for f in s.frontiers:
        if f.claimed_by is not None:
            continue
        unclaimed += 1
        pp += _card_synergy(f.sides[pid].get_key())
        op += _card_synergy(f.sides[opp].get_key())
    denom = unclaimed * 2.0
    return (pp - op) / denom if denom else 0.0


def _board_pressure(
    s: SchottenTottenState, pid: int, opp: int
) -> float:
    diff = 0
    unclaimed = 0
    for f in s.frontiers:
        if f.claimed_by is not None:
            continue
        unclaimed += 1
        diff += len(f.sides[pid].cards) - len(f.sides[opp].cards)
    denom = unclaimed * CARDS_PER_SIDE
    return diff / denom if denom else 0.0


def _virtual_claimables(
    s: SchottenTottenState, pid: int, opp: int
) -> float:
    """Graded [-1, 1] heuristic on whether each full side is virtually claimed.

    Option A from the plan: instead of enumerating C(n, k) opponent
    completions (exact but ~82% of old heuristic cost), upper-bound the
    opponent's reachable power from the public unrevealed pool in O(n).
    This keeps the cheap case of "opponent provably can't catch up" and
    grades the uncertain middle ground smoothly.

    Only considers public information — no opp_hand / deck-order leak.
    """
    unrevealed = s.public_unrevealed_pool(pid)
    pv = ov = 0.0
    denom = 0
    for f in s.frontiers:
        if f.claimed_by is not None:
            continue
        denom += 1
        if f.sides[pid].is_full:
            pv += _side_claim_margin(f.sides[pid], f.sides[opp], unrevealed)
        if f.sides[opp].is_full:
            ov += _side_claim_margin(f.sides[opp], f.sides[pid], unrevealed)
    if denom == 0:
        return 0.0
    return (pv - ov) / denom


def _side_claim_margin(
    my_side, opp_side, unrevealed: list
) -> float:
    """Graded margin in [-1, 1] for a single full side.

    +1.0  — opponent provably cannot meet or beat my combination.
     0.0  — opponent can at best tie my combination.
    -1.0  — opponent can dominate from the remaining pool.

    Cost: O(n) scan over ``unrevealed`` + O(n) scan over values.
    """
    p_power = my_side.power
    p_sum = my_side.card_sum

    opp_key = opp_side.get_key()
    needed = CARDS_PER_SIDE - len(opp_key)
    if needed > len(unrevealed):
        return 1.0
    if needed <= 0:
        o_power, o_sum = combination_power(opp_key)
        if o_power > p_power or (o_power == p_power and o_sum > p_sum):
            return -1.0
        if o_power == p_power and o_sum == p_sum:
            return 0.0
        return 1.0

    best_opp_power = _upper_bound_power(opp_key, unrevealed, needed)
    if best_opp_power[0] > p_power:
        return -1.0
    if best_opp_power[0] == p_power and best_opp_power[1] > p_sum:
        return -1.0
    if best_opp_power[0] == p_power and best_opp_power[1] == p_sum:
        return 0.0
    return 1.0


def _upper_bound_power(
    opp_key: Tuple, unrevealed: list, needed: int
) -> Tuple[int, int]:
    """Best (rank, sum) the opponent could reach by adding *needed* cards.

    Cheap upper-bound rather than an exact max: it overestimates power
    slightly (favouring safe CLAIM decisions in the direction of "the
    opponent might still win") which is the conservative bias we want.
    """
    from games.schotten_totten.cards import COLORS, NUM_VALUES

    existing_values = [v for v, _ in opp_key]
    existing_colors = [c for _, c in opp_key]
    existing_sum = sum(existing_values)

    pool_by_color: Dict[str, List[int]] = {c: [] for c in COLORS}
    pool_values: List[int] = []
    for card in unrevealed:
        pool_by_color[card.color].append(card.value)
        pool_values.append(card.value)
    for vs in pool_by_color.values():
        vs.sort(reverse=True)
    pool_values.sort(reverse=True)

    best_rank = int(CombinationRank.HIGH_CARD)
    best_sum = existing_sum + sum(pool_values[:needed])

    def _can_straight_flush() -> Optional[int]:
        # Need 3 consecutive values in a single color.
        for color in COLORS:
            have_vals = set(
                v for v, c in opp_key if c == color
            ) | set(pool_by_color[color])
            if len(existing_colors) > 0 and any(c != color for c in existing_colors):
                continue
            for low in range(1, NUM_VALUES - 1):
                if low in have_vals and low + 1 in have_vals and low + 2 in have_vals:
                    return low + (low + 1) + (low + 2)
        return None

    def _can_three_of_a_kind() -> Optional[int]:
        existing_counts: Dict[int, int] = {}
        for v in existing_values:
            existing_counts[v] = existing_counts.get(v, 0) + 1
        pool_counts: Dict[int, int] = {}
        for v in pool_values:
            pool_counts[v] = pool_counts.get(v, 0) + 1
        best = None
        for v in range(1, NUM_VALUES + 1):
            have = existing_counts.get(v, 0) + pool_counts.get(v, 0)
            if have >= CARDS_PER_SIDE and existing_counts.get(v, 0) == len(existing_values):
                sum_v = v * CARDS_PER_SIDE
                if best is None or sum_v > best:
                    best = sum_v
        return best

    def _can_flush() -> Optional[int]:
        # Need all 3 same color.
        if existing_colors and len(set(existing_colors)) > 1:
            return None
        target_color = existing_colors[0] if existing_colors else None
        best = None
        for color in COLORS:
            if target_color is not None and color != target_color:
                continue
            have_vals = sorted(
                [v for v, c in opp_key if c == color]
                + pool_by_color[color],
                reverse=True,
            )
            if len(have_vals) >= CARDS_PER_SIDE:
                sum_v = existing_sum + sum(
                    pool_by_color[color][: CARDS_PER_SIDE - len(existing_values)]
                )
                if best is None or sum_v > best:
                    best = sum_v
        return best

    def _can_straight() -> Optional[int]:
        have_vals_existing = set(existing_values)
        pool_val_set = set(pool_values)
        best = None
        for low in range(1, NUM_VALUES - 1):
            wanted = {low, low + 1, low + 2}
            if not have_vals_existing.issubset(wanted):
                continue
            missing = wanted - have_vals_existing
            if missing.issubset(pool_val_set):
                sum_v = sum(wanted)
                if best is None or sum_v > best:
                    best = sum_v
        return best

    sf = _can_straight_flush()
    if sf is not None:
        best_rank = int(CombinationRank.STRAIGHT_FLUSH)
        best_sum = sf
        return (best_rank, best_sum)

    toak = _can_three_of_a_kind()
    if toak is not None:
        best_rank = int(CombinationRank.THREE_OF_A_KIND)
        best_sum = toak
        return (best_rank, best_sum)

    fl = _can_flush()
    if fl is not None and int(CombinationRank.FLUSH) > best_rank:
        best_rank = int(CombinationRank.FLUSH)
        best_sum = fl

    st = _can_straight()
    if (
        st is not None
        and int(CombinationRank.STRAIGHT) >= best_rank
        and (int(CombinationRank.STRAIGHT) > best_rank or st > best_sum)
    ):
        best_rank = int(CombinationRank.STRAIGHT)
        best_sum = st

    return (best_rank, best_sum)


# ---------------------------------------------------------------------------
# New heuristic terms (weights default to 0.0 — reserved for GA tuning)
# ---------------------------------------------------------------------------

def _hand_quality(s: SchottenTottenState, pid: int, opp: int) -> float:
    """Best marginal Δ-synergy my hand can contribute to any open frontier.

    Answers "how much unrealized potential do I still hold?" — the board
    terms ignore cards not yet played.
    """
    hand = s.hands[pid]
    if not hand:
        return 0.0
    open_sides = [
        f.sides[pid] for f in s.frontiers
        if f.claimed_by is None and not f.sides[pid].is_full
    ]
    if not open_sides:
        return 0.0
    total = 0.0
    for card in hand:
        card_key = (card.value, card.color)
        best = 0.0
        for side in open_sides:
            old_key = side.get_key()
            delta = _card_synergy_after_add(old_key, card_key) - _card_synergy(old_key)
            if delta > best:
                best = delta
        total += best
    # Normalise: HAND_SIZE * ~1.5 is a generous upper bound on sum-of-deltas.
    from games.schotten_totten.state import HAND_SIZE
    return max(-1.0, min(1.0, total / (HAND_SIZE * 1.5)))


def _threat_max(s: SchottenTottenState, pid: int, opp: int) -> float:
    """Max-over-windows aggregator for adjacent-claim threats.

    Compared to ``_winning_paths`` / ``_imminent_threats`` which average
    across all 3-windows, this returns the single strongest threat so a
    2-in-a-row doesn't get drowned out by 6 neutral windows.
    """
    best_p = best_o = 0
    for i in range(NUM_FRONTIERS - 2):
        pc = oc = 0
        p_ok = o_ok = True
        for j in range(3):
            cb = s.frontiers[i + j].claimed_by
            if cb == pid:
                pc += 1
            elif cb == opp:
                oc += 1
            if cb == opp:
                p_ok = False
            if cb == pid:
                o_ok = False
        if p_ok and pc > best_p:
            best_p = pc
        if o_ok and oc > best_o:
            best_o = oc
    return (best_p - best_o) / 3.0


def _dead_card_awareness(
    s: SchottenTottenState, pid: int, opp: int
) -> float:
    """Penalize in-progress same-value pairs whose completion is unreachable.

    A pair of 9s on a side is only a future three-of-a-kind if at least
    one more 9 exists in the unseen pool. If all remaining 9s are on
    played sides or in my own hand elsewhere, the pair is dead weight.
    """
    unrevealed = s.public_unrevealed_pool(pid)
    unrevealed_values_by_color: Dict[Tuple[int, str], bool] = {}
    for c in unrevealed:
        unrevealed_values_by_color[(c.value, c.color)] = True

    def _dead_bonus(side) -> float:
        if len(side.cards) != 2:
            return 0.0
        v0, v1 = side.cards[0].value, side.cards[1].value
        if v0 != v1:
            return 0.0
        remaining = sum(
            1 for color in {c.color for c in side.cards}.symmetric_difference(
                set(c[1] for c in unrevealed_values_by_color if c[0] == v0)
            )
        )
        if remaining == 0:
            return 1.0
        return 0.0

    p_dead = o_dead = 0
    for f in s.frontiers:
        if f.claimed_by is not None:
            continue
        p_dead += _dead_bonus(f.sides[pid])
        o_dead += _dead_bonus(f.sides[opp])
    # Negative sign: my dead cards are *bad* for me.
    return (o_dead - p_dead) / NUM_FRONTIERS


def _tempo(s: SchottenTottenState, pid: int, opp: int) -> float:
    """Turn-advantage signal. Small positive if it's my turn."""
    return 0.2 if s.current_player_id == pid else -0.2


def _color_diversity(
    s: SchottenTottenState, pid: int, opp: int
) -> float:
    """How many distinct colors remain in my hand (normalised).

    Running out of a color kills all straight-flush plans. Higher is
    better up to a saturation point.
    """
    from games.schotten_totten.cards import COLORS
    hand = s.hands[pid]
    if not hand:
        return 0.0
    colors = len({c.color for c in hand})
    return max(-1.0, min(1.0, (colors / len(COLORS)) * 2 - 1))
