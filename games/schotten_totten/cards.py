"""
Card domain objects for Schotten Totten.

54 clan cards: 6 colors × 9 values. Combinations are ranked as:
  Straight Flush (4) > Three of a Kind (3) > Flush (2) > Straight (1) > Sum (0)
"""

from __future__ import annotations

import random
from enum import IntEnum
from functools import lru_cache
from typing import List, Optional, Tuple, Union


class CombinationRank(IntEnum):
    HIGH_CARD = 0
    STRAIGHT = 1
    FLUSH = 2
    THREE_OF_A_KIND = 3
    STRAIGHT_FLUSH = 4


COLORS = ("red", "green", "blue", "yellow", "purple", "brown")
NUM_VALUES = 9
CARDS_PER_SIDE = 3
ALL_CARD_KEYS: Tuple[Tuple[int, str], ...] = tuple(
    (value, color) for color in COLORS for value in range(1, NUM_VALUES + 1)
)


def _color_abbrev(color: str) -> str:
    """Short stable tag for display (avoids blue/brown both mapping to 'B')."""
    if color == "blue":
        return "Bl"
    if color == "brown":
        return "Br"
    return color[0].upper()


class ClanCard:
    """A clan card with a value (1-9) and a color."""

    __slots__ = ("value", "color")

    def __init__(self, value: int, color: str) -> None:
        self.value = value
        self.color = color

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ClanCard):
            return NotImplemented
        return self.value == other.value and self.color == other.color

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, ClanCard):
            return NotImplemented
        return (self.value, self.color) < (other.value, other.color)

    def __hash__(self) -> int:
        return hash((self.value, self.color))

    def __repr__(self) -> str:
        return f"{self.value}{_color_abbrev(self.color)}"

    def to_tuple(self) -> Tuple[int, str]:
        return (self.value, self.color)


class Deck:
    """A shuffled deck of 54 clan cards."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.cards: List[ClanCard] = [
            ClanCard(v, c) for c in COLORS for v in range(1, NUM_VALUES + 1)
        ]
        rng = random.Random(seed)
        rng.shuffle(self.cards)

    def draw(self) -> Optional[ClanCard]:
        return self.cards.pop(0) if self.cards else None

    @property
    def is_empty(self) -> bool:
        return len(self.cards) == 0

    def __len__(self) -> int:
        return len(self.cards)


# ---------------------------------------------------------------------------
# Combination evaluation (with LRU caching for search performance)
# ---------------------------------------------------------------------------

def cards_to_key(cards: List[ClanCard]) -> Tuple[Tuple[int, str], ...]:
    """Convert cards to a hashable sorted tuple for caching."""
    return tuple(sorted((c.value, c.color) for c in cards))


def append_card_to_key(
    key: Tuple[Tuple[int, str], ...],
    card: Union[ClanCard, Tuple[int, str]],
) -> Tuple[Tuple[int, str], ...]:
    """Return ``key`` plus one card while preserving card-key ordering.

    Schotten Totten search builds many 1-3 card side keys. Calling
    ``sorted`` for every hypothetical PLAY shows up in MCTS profiles; this
    helper keeps the same canonical order with a tiny linear insertion over
    at most three cards.
    """

    item = card if isinstance(card, tuple) else (card.value, card.color)
    return append_card_tuple_to_key(key, item)


def append_card_tuple_to_key(
    key: Tuple[Tuple[int, str], ...],
    item: Tuple[int, str],
) -> Tuple[Tuple[int, str], ...]:
    """Fast path for adding an already-normalized card tuple to a side key."""

    if not key:
        return (item,)
    if len(key) == 1:
        first = key[0]
        if item < first:
            return (item, first)
        return (first, item)
    if len(key) == 2:
        first, second = key
        if item < first:
            return (item, first, second)
        if item < second:
            return (first, item, second)
        return (first, second, item)

    for index, existing in enumerate(key):
        if item < existing:
            return key[:index] + (item,) + key[index:]
    return key + (item,)


@lru_cache(maxsize=65_536)
def combination_power(key: Tuple[Tuple[int, str], ...]) -> Tuple[int, int]:
    """Compute (rank, sum) for a complete set of 3 cards.

    Returns (0, 0) for incomplete sets.
    """
    if len(key) != CARDS_PER_SIDE:
        return (0, 0)

    values = sorted(k[0] for k in key)
    colors = [k[1] for k in key]
    card_sum = sum(values)

    is_straight = (values[-1] - values[0] == 2) and (len(set(values)) == 3)
    is_flush = len(set(colors)) == 1
    is_three = len(set(values)) == 1

    if is_straight and is_flush:
        rank = CombinationRank.STRAIGHT_FLUSH
    elif is_three:
        rank = CombinationRank.THREE_OF_A_KIND
    elif is_flush:
        rank = CombinationRank.FLUSH
    elif is_straight:
        rank = CombinationRank.STRAIGHT
    else:
        rank = CombinationRank.HIGH_CARD

    return (int(rank), card_sum)
