"""
Card utilities for the Odin card game.

54 cards: 6 colors x 9 values (1-9). Same physical deck as Schotten Totten
but the game mechanics are completely different — Odin is a climbing/shedding
game where card values are *concatenated* to form multi-digit numbers.

Key rule: when multiple cards are played, their values are arranged in
descending order to form a combined number (e.g. 6, 4, 2 → 642).
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from typing import Dict, List, Set, Tuple

Card = Tuple[int, int]  # (value 1-9, color 0-5)

NUM_VALUES = 9
NUM_COLORS = 6
HAND_SIZE = 9
TOTAL_CARDS = 54
COLOR_NAMES = ("red", "green", "blue", "yellow", "purple", "brown")


def make_deck() -> List[Card]:
    """Full 54-card deck, unshuffled."""
    return [(v, c) for c in range(NUM_COLORS) for v in range(1, NUM_VALUES + 1)]


def card_str(card: Card) -> str:
    return f"{card[0]}{COLOR_NAMES[card[1]][0].upper()}"


def hand_str(cards: List[Card]) -> str:
    return " ".join(card_str(c) for c in sorted(cards, key=lambda c: (c[0], c[1])))


# ---------------------------------------------------------------------------
# Combined value: cards are arranged in descending order to form a number
# ---------------------------------------------------------------------------

def combined_value(cards: List[Card]) -> int:
    """Compute the combined multi-digit number from card values.

    Values are sorted descending and concatenated as digits.
    E.g. cards with values [6, 4, 2] → 642.
    """
    if not cards:
        return 0
    return _combined_value_cached(tuple(c[0] for c in cards))


@lru_cache(maxsize=4096)
def _combined_value_cached(values: Tuple[int, ...]) -> int:
    digits = sorted(values, reverse=True)
    result = 0
    for d in digits:
        result = result * 10 + d
    return result


# ---------------------------------------------------------------------------
# Valid play generation
# ---------------------------------------------------------------------------

def is_uniform(hand: List[Card]) -> bool:
    """True if all cards share a color or all share a value."""
    n = len(hand)
    if n <= 1:
        return True
    c0, v0 = hand[0][1], hand[0][0]
    same_color = True
    same_value = True
    for i in range(1, n):
        if hand[i][1] != c0:
            same_color = False
        if hand[i][0] != v0:
            same_value = False
        if not same_color and not same_value:
            return False
    return True


def _combos_from_groups(
    groups: Dict[int, List[Card]], count: int
) -> List[Tuple[Card, ...]]:
    """All subsets of given size from pre-grouped cards."""
    results: List[Tuple[Card, ...]] = []
    for cards in groups.values():
        if len(cards) >= count:
            for combo in combinations(cards, count):
                results.append(combo)
    return results


def valid_plays(
    hand: List[Card], table_count: int, table_value: int
) -> List[Tuple[Card, ...]]:
    """Generate all valid card plays from hand.

    Args:
        hand: Current player's hand.
        table_count: Number of cards currently on the table (0 at trick start).
        table_value: Combined value of table cards.

    Returns:
        List of card tuples that can be legally played.

    Hot-path note: this function is called on every ``legal_actions``
    invocation inside tree search + MCTS rollouts. Because search
    re-enters the same (hand, table) configurations thousands of times
    per move — especially in MCTS where the same rollout state is
    reached from many different iterations — we memoize on the
    canonicalised key. The session-1 profiler showed ``_count_valid_plays``
    (the heuristic's fingerprint of this function) as 6-9 % of wall
    time; caching the full result list extends that win to the primary
    enumeration path.

    Key canonicalisation uses ``frozenset`` — order-independent, O(n)
    to build (cheaper than ``tuple(sorted(...))``), and Odin hands have
    no duplicate cards (all 54 are unique). This maximises the cache
    hit rate: two hands with the same contents in different orders
    collide to the same cache entry.
    """
    return list(_valid_plays_cached(frozenset(hand), table_count, table_value))


@lru_cache(maxsize=8192)
def _valid_plays_cached(
    hand_key: "frozenset[Card]", table_count: int, table_value: int
) -> Tuple[Tuple[Card, ...], ...]:
    """Memoized body of :func:`valid_plays`.

    Stored as an immutable tuple of tuples so callers can't mutate the
    cached value. ``valid_plays`` re-wraps it in a fresh list at the
    call site.

    Keying: frozenset of hand cards (order-independent) + integer
    ``table_count`` + integer ``table_value``. Odin hands never contain
    duplicates (54 unique cards), so a frozenset uniquely represents
    the hand's multiset — and it's cheaper to build than sorting.
    """
    if not hand_key:
        return ()

    if table_count == 0:
        counts: Tuple[int, ...] = tuple(range(1, len(hand_key) + 1))
    else:
        counts = (table_count, table_count + 1)

    sorted_hand = sorted(hand_key)
    by_color: Dict[int, List[Card]] = {}
    by_value: Dict[int, List[Card]] = {}
    for c in sorted_hand:
        by_color.setdefault(c[1], []).append(c)
        by_value.setdefault(c[0], []).append(c)

    seen: Set[Tuple[Card, ...]] = set()
    results: List[Tuple[Card, ...]] = []

    for count in counts:
        if count > len(hand_key):
            continue

        for combo in _combos_from_groups(by_color, count):
            if combo not in seen:
                cv = _combined_value_cached(tuple(c[0] for c in combo))
                if cv > table_value:
                    seen.add(combo)
                    results.append(combo)

        for combo in _combos_from_groups(by_value, count):
            if combo not in seen:
                cv = _combined_value_cached(tuple(c[0] for c in combo))
                if cv > table_value:
                    seen.add(combo)
                    results.append(combo)

    return tuple(results)
