"""Mutable state for Klondike solitaire."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from games.solitaire.cards import Card, full_deck

NUM_TABLEAU_COLUMNS = 7
INITIAL_TABLEAU_HIDDEN_CARDS = sum(range(NUM_TABLEAU_COLUMNS))
DRAW_COUNT = 3
FOUNDATION_TARGET_RANK = 13
POSITION_REPEAT_LOSS_THRESHOLD = 10


@dataclass(frozen=True)
class TableauCard:
    card: Card
    face_up: bool

    def flipped_up(self) -> TableauCard:
        if self.face_up:
            return self
        return TableauCard(self.card, True)


@dataclass(frozen=True)
class SolitaireAction:
    """Hashable move object used by agents and UI adapters."""

    kind: str
    source_col: int = -1
    target_col: int = -1
    count: int = 0


@dataclass
class SolitaireState:
    tableau: list[list[TableauCard]]
    stock: list[Card]
    waste: list[Card]
    foundations: dict[str, list[Card]]
    turn: int = 0
    stock_order_known: bool = False
    seen_positions: dict[tuple, int] = field(default_factory=dict)
    seen_public_positions: dict[tuple, int] = field(default_factory=dict)
    lost_reason: str | None = None
    rules_variant: str = "classic_klondike"
    _position_key_cache: tuple | None = field(default=None, init=False, repr=False)
    _public_position_key_cache: tuple | None = field(default=None, init=False, repr=False)
    _canonical_public_key_cache: tuple | None = field(default=None, init=False, repr=False)
    _exact_state_key_cache: tuple | None = field(default=None, init=False, repr=False)
    _progress_signatures_cache: frozenset[tuple] | None = field(
        default=None,
        init=False,
        repr=False,
    )

    @classmethod
    def new_game(
        cls, seed: int | None = None, rules_variant: str = "classic_klondike"
    ) -> SolitaireState:
        rng = random.Random(seed)
        deck = full_deck()
        rng.shuffle(deck)

        tableau: list[list[TableauCard]] = [[] for _ in range(NUM_TABLEAU_COLUMNS)]
        # ``deck.pop()`` is the top of the face-down deck. Each column gets
        # N-1 hidden cards and one exposed top card.
        for col in range(NUM_TABLEAU_COLUMNS):
            for row in range(col + 1):
                tableau[col].append(TableauCard(card=deck.pop(), face_up=(row == col)))

        state = cls(
            tableau=tableau,
            stock=deck,
            waste=[],
            foundations={suit: [] for suit in ("clubs", "diamonds", "hearts", "spades")},
            turn=0,
            rules_variant=rules_variant,
        )
        state.record_current_position()
        return state

    def copy(self) -> SolitaireState:
        return SolitaireState(
            tableau=[col[:] for col in self.tableau],
            stock=self.stock[:],
            waste=self.waste[:],
            foundations={suit: pile[:] for suit, pile in self.foundations.items()},
            turn=self.turn,
            stock_order_known=self.stock_order_known,
            seen_positions=dict(self.seen_positions),
            seen_public_positions=dict(self.seen_public_positions),
            lost_reason=self.lost_reason,
            rules_variant=self.rules_variant,
        )

    def restore_sampled_repetition_history(self) -> None:
        """Rebuild reachable exact positions from the public trace in this world."""
        hidden = [[entry.card.id for entry in col if not entry.face_up] for col in self.tableau]
        stock_ids = tuple(card.id for card in self.stock)
        self.seen_positions = {}
        for public_key, count in self.seen_public_positions.items():
            stock, waste, foundations, tableau, known = public_key
            # Recycled stock stays known. Before recycling it can only shrink.
            if not known and (self.stock_order_known or stock > len(stock_ids)):
                continue
            # Exposed cards never turn face down again. Earlier, deeper hidden
            # prefixes cannot recur and need no guessed identities.
            if any(
                sum(not up for _, up in col) != len(prefix)
                for col, prefix in zip(tableau, hidden, strict=True)
            ):
                continue
            exact_tableau = tuple(
                tuple((card if up else prefix[i], up) for i, (card, up) in enumerate(col))
                for col, prefix in zip(tableau, hidden, strict=True)
            )
            exact_stock = stock if known else stock_ids[:stock]
            self.seen_positions[(exact_tableau, exact_stock, waste, foundations, known)] = count
        self.seen_positions.setdefault(self.position_key(), 1)
        self.invalidate_history_key_cache()

    def invalidate_key_caches(self) -> None:
        self._position_key_cache = None
        self._public_position_key_cache = None
        self._canonical_public_key_cache = None
        self._exact_state_key_cache = None
        self._progress_signatures_cache = None

    def invalidate_history_key_cache(self) -> None:
        self._exact_state_key_cache = None

    @property
    def is_won(self) -> bool:
        return all(len(pile) == FOUNDATION_TARGET_RANK for pile in self.foundations.values())

    @property
    def is_lost(self) -> bool:
        return self.lost_reason is not None

    @property
    def foundation_count(self) -> int:
        return sum(len(pile) for pile in self.foundations.values())

    @property
    def face_up_tableau_count(self) -> int:
        return sum(1 for col in self.tableau for entry in col if entry.face_up)

    @property
    def face_down_tableau_count(self) -> int:
        return sum(1 for col in self.tableau for entry in col if not entry.face_up)

    def top_waste(self) -> Card | None:
        return self.waste[-1] if self.waste else None

    def top_tableau_card(self, col: int) -> Card | None:
        if not 0 <= col < NUM_TABLEAU_COLUMNS or not self.tableau[col]:
            return None
        entry = self.tableau[col][-1]
        return entry.card if entry.face_up else None

    def to_tuple(self) -> tuple:
        """Exact hashable representation for tests and undo checks."""

        return (
            tuple(tuple((entry.card.id, entry.face_up) for entry in col) for col in self.tableau),
            tuple(card.id for card in self.stock),
            tuple(card.id for card in self.waste),
            tuple(
                (suit, tuple(card.id for card in self.foundations[suit]))
                for suit in sorted(self.foundations)
            ),
            self.turn,
            self.stock_order_known,
            self.lost_reason,
        )

    def position_key(self) -> tuple:
        """Exact position key excluding turn counters and repetition history."""

        if self._position_key_cache is not None:
            return self._position_key_cache

        key = (
            tuple(tuple((entry.card.id, entry.face_up) for entry in col) for col in self.tableau),
            tuple(card.id for card in self.stock),
            tuple(card.id for card in self.waste),
            tuple(
                (suit, tuple(card.id for card in self.foundations[suit]))
                for suit in sorted(self.foundations)
            ),
            self.stock_order_known,
        )
        self._position_key_cache = key
        return key

    def public_position_key(self) -> tuple:
        """Observable position key excluding hidden card identities and turns."""

        if self._public_position_key_cache is not None:
            return self._public_position_key_cache

        key = (
            tuple(card.id for card in self.stock) if self.stock_order_known else len(self.stock),
            tuple(card.id for card in self.waste),
            tuple(
                (suit, tuple(card.id for card in self.foundations[suit]))
                for suit in sorted(self.foundations)
            ),
            tuple(
                tuple((entry.card.id if entry.face_up else None, entry.face_up) for entry in col)
                for col in self.tableau
            ),
            self.stock_order_known,
        )
        self._public_position_key_cache = key
        return key

    def position_keys(self) -> tuple[tuple, tuple]:
        """Return exact and public position keys, filling both caches together."""

        if self._position_key_cache is not None and self._public_position_key_cache is not None:
            return self._position_key_cache, self._public_position_key_cache

        stock_ids = tuple(card.id for card in self.stock)
        waste_ids = tuple(card.id for card in self.waste)
        foundation_key = tuple(
            (suit, tuple(card.id for card in self.foundations[suit]))
            for suit in sorted(self.foundations)
        )
        exact_tableau = tuple(
            tuple((entry.card.id, entry.face_up) for entry in col) for col in self.tableau
        )
        public_tableau = tuple(
            tuple((entry.card.id if entry.face_up else None, entry.face_up) for entry in col)
            for col in self.tableau
        )

        exact_key = (
            exact_tableau,
            stock_ids,
            waste_ids,
            foundation_key,
            self.stock_order_known,
        )
        public_key = (
            stock_ids if self.stock_order_known else len(self.stock),
            waste_ids,
            foundation_key,
            public_tableau,
            self.stock_order_known,
        )
        self._position_key_cache = exact_key
        self._public_position_key_cache = public_key
        return exact_key, public_key

    def canonical_public_position_key(self) -> tuple:
        """Observable position key modulo permutation of tableau columns."""
        if self._canonical_public_key_cache is not None:
            return self._canonical_public_key_cache

        columns = []
        for col in self.tableau:
            hidden_count = 0
            visible_ids = []
            for entry in col:
                if entry.face_up:
                    visible_ids.append(entry.card.id)
                else:
                    hidden_count += 1
            columns.append((hidden_count, tuple(visible_ids)))

        key = (
            tuple(card.id for card in self.stock) if self.stock_order_known else len(self.stock),
            tuple(card.id for card in self.waste),
            tuple((suit, len(self.foundations[suit])) for suit in sorted(self.foundations)),
            tuple(sorted(columns)),
            self.stock_order_known,
            self.lost_reason,
        )
        self._canonical_public_key_cache = key
        return key

    def exact_state_key(self) -> tuple:
        """Exact hashable key for local transposition tables."""

        if self._exact_state_key_cache is not None:
            return self._exact_state_key_cache

        key = (
            self.position_key(),
            self.turn,
            self.lost_reason,
            frozenset(self.seen_positions.items()),
            frozenset(self.seen_public_positions.items()),
        )
        self._exact_state_key_cache = key
        return key

    def record_current_position(
        self,
        repeat_loss_threshold: int = POSITION_REPEAT_LOSS_THRESHOLD,
    ) -> tuple[tuple, int, tuple, int]:
        key, public_key = self.position_keys()
        count = self.seen_positions.get(key, 0)
        if count + 1 >= repeat_loss_threshold and self.lost_reason is None:
            self.lost_reason = "repeated_position"
            self._exact_state_key_cache = None
        self.seen_positions[key] = count + 1
        public_count = self.seen_public_positions.get(public_key, 0)
        self.seen_public_positions[public_key] = public_count + 1
        self.invalidate_history_key_cache()
        return key, count, public_key, public_count


@dataclass
class UndoToken:
    tableau: list[list[TableauCard]]
    stock: list[Card]
    waste: list[Card]
    foundations: dict[str, list[Card]]
    turn: int
    stock_order_known: bool
    lost_reason: str | None
    recorded_position: tuple[tuple, int, tuple, int] | None = None
    position_key_cache: tuple | None = None
    public_position_key_cache: tuple | None = None
    canonical_public_key_cache: tuple | None = None
    exact_state_key_cache: tuple | None = None
    progress_signatures_cache: frozenset[tuple] | None = None


def _card_can_move_to_foundation(state: SolitaireState, card: Card) -> bool:
    return card.rank == len(state.foundations[card.suit]) + 1
