"""Card primitives for Klondike solitaire."""

from __future__ import annotations

from dataclasses import dataclass, field

SUITS: tuple[str, ...] = ("clubs", "diamonds", "hearts", "spades")
RED_SUITS: frozenset[str] = frozenset({"diamonds", "hearts"})
RANKS: tuple[int, ...] = tuple(range(1, 14))
SUIT_INDEX: dict[str, int] = {suit: idx for idx, suit in enumerate(SUITS)}
SUIT_COLORS: dict[str, str] = {
    suit: "red" if suit in RED_SUITS else "black" for suit in SUITS
}

SUIT_LABELS: dict[str, str] = {
    "clubs": "C",
    "diamonds": "D",
    "hearts": "H",
    "spades": "S",
}

RANK_LABELS: dict[int, str] = {
    1: "A",
    11: "J",
    12: "Q",
    13: "K",
}


@dataclass(frozen=True, order=True)
class Card:
    """A standard playing card.

    Ranks are encoded Ace=1 through King=13. Suit order is fixed by
    ``SUITS`` so card ids are stable across processes.
    """

    suit: str
    rank: int
    _id: int = field(init=False, repr=False, compare=False)
    _color: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.suit not in SUITS:
            raise ValueError(f"Unknown suit: {self.suit!r}")
        if self.rank not in RANKS:
            raise ValueError(f"Rank must be 1..13, got {self.rank!r}")
        object.__setattr__(self, "_id", SUIT_INDEX[self.suit] * 13 + (self.rank - 1))
        object.__setattr__(self, "_color", SUIT_COLORS[self.suit])

    @property
    def color(self) -> str:
        return self._color

    @property
    def id(self) -> int:
        return self._id

    @property
    def rank_label(self) -> str:
        return RANK_LABELS.get(self.rank, str(self.rank))

    @property
    def suit_label(self) -> str:
        return SUIT_LABELS[self.suit]

    @property
    def label(self) -> str:
        return f"{self.rank_label}{self.suit_label}"

    def to_payload(self) -> dict[str, object]:
        return {
            "id": self.id,
            "suit": self.suit,
            "rank": self.rank,
            "rank_label": self.rank_label,
            "suit_label": self.suit_label,
            "color": self.color,
            "label": self.label,
        }


def full_deck() -> list[Card]:
    """Return a fresh ordered 52-card deck."""

    return [Card(suit=suit, rank=rank) for suit in SUITS for rank in RANKS]


def card_from_id(card_id: int) -> Card:
    if not 0 <= card_id < 52:
        raise ValueError(f"card_id must be in [0, 52), got {card_id!r}")
    suit = SUITS[card_id // 13]
    rank = (card_id % 13) + 1
    return Card(suit=suit, rank=rank)
