"""
Game state for Schotten Totten.

Encapsulates the full game state: deck, two hands, nine frontiers,
turn info, and winner status. Supports in-place apply/undo for search.

Chance model:
    After a PLAY action, if the deck is not empty the state enters a
    draw-pending phase. The next action is a DRAW chance node — Nature
    picks a card from the remaining deck with uniform probability.
    This makes the randomness explicit for algorithms like ISMCTS.
"""

from __future__ import annotations

import random
from functools import lru_cache
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

from games.schotten_totten.cards import (
    ALL_CARD_KEYS,
    CARDS_PER_SIDE,
    ClanCard,
    Deck,
    append_card_tuple_to_key,
    cards_to_key,
    combination_power,
)

NUM_FRONTIERS = 9
HAND_SIZE = 6
WIN_TOTAL = 5
WIN_ADJACENT = 3
FRONTIER_WINDOWS = tuple(
    (start, start + 1, start + 2)
    for start in range(NUM_FRONTIERS - WIN_ADJACENT + 1)
)

Move = Tuple[Any, ...]
UndoToken = Tuple[Any, ...]
CARD_KEY_TO_BIT: Dict[Tuple[int, str], int] = {
    card_key: 1 << index for index, card_key in enumerate(ALL_CARD_KEYS)
}
ALL_CARDS_MASK = (1 << len(ALL_CARD_KEYS)) - 1
CompletionCandidate = Tuple[int, int, int]


class Side:
    """One player's side of a frontier (up to 3 cards)."""

    __slots__ = ("cards", "power", "card_sum", "_full", "_key")

    def __init__(self) -> None:
        self.cards: List[ClanCard] = []
        self.power: int = 0
        self.card_sum: int = 0
        self._full: bool = False
        self._key: Optional[Tuple] = None

    @property
    def is_full(self) -> bool:
        return self._full

    def add_card(self, card: ClanCard) -> None:
        self.cards.append(card)
        self._key = None
        self._full = len(self.cards) >= CARDS_PER_SIDE
        if self._full:
            self._recompute()

    def remove_card(self, card: ClanCard) -> None:
        self.cards.remove(card)
        self._key = None
        self._full = len(self.cards) >= CARDS_PER_SIDE
        self.power = 0
        self.card_sum = 0

    def get_key(self) -> Tuple:
        if self._key is None:
            self._key = cards_to_key(self.cards)
        return self._key

    def _recompute(self) -> None:
        key = self.get_key()
        self.power, self.card_sum = combination_power(key)

    def __repr__(self) -> str:
        return " ".join(repr(c) for c in self.cards)


class Frontier:
    """A single contested frontier with two sides."""

    __slots__ = ("index", "sides", "claimed_by")

    def __init__(self, index: int) -> None:
        self.index = index
        self.sides: Tuple[Side, Side] = (Side(), Side())
        self.claimed_by: Optional[int] = None

    def winner(self) -> int:
        """Direct comparison when both sides are full. Returns player_id."""
        s0, s1 = self.sides
        if s0.power != s1.power:
            return 0 if s0.power > s1.power else 1
        if s0.card_sum != s1.card_sum:
            return 0 if s0.card_sum > s1.card_sum else 1
        return 0  # tie goes to first player

    def can_be_claimed_by(
        self, player_id: int, unrevealed: List[ClanCard]
    ) -> bool:
        if self.claimed_by is not None:
            return False
        if not self.sides[player_id].is_full:
            return False

        opp = 1 - player_id
        if self.sides[opp].is_full:
            return self.winner() == player_id

        return self._opponent_cannot_win(player_id, opp, unrevealed)

    def can_be_claimed_by_key(
        self,
        player_id: int,
        unrevealed_key: Tuple[Tuple[int, str], ...],
    ) -> bool:
        """Claim check variant for hot paths that already have public keys."""
        return self.can_be_claimed_by_mask(player_id, _cards_mask(unrevealed_key))

    def can_be_claimed_by_mask(
        self,
        player_id: int,
        unrevealed_mask: int,
    ) -> bool:
        """Claim check variant for hot paths that already have public masks."""
        if self.claimed_by is not None:
            return False
        if not self.sides[player_id].is_full:
            return False

        opp = 1 - player_id
        if self.sides[opp].is_full:
            return self.winner() == player_id

        player_side = self.sides[player_id]
        opp_key = self.sides[opp].get_key()
        needed = CARDS_PER_SIDE - len(opp_key)
        if needed > _mask_card_count(unrevealed_mask):
            return True
        return not _completion_can_beat_mask(
            opp_key,
            unrevealed_mask,
            needed,
            player_side.power,
            player_side.card_sum,
        )

    def _opponent_cannot_win(
        self, player_id: int, opp_id: int, unrevealed: List[ClanCard]
    ) -> bool:
        player_side = self.sides[player_id]
        opp_side = self.sides[opp_id]
        opp_cards = opp_side.cards
        needed = CARDS_PER_SIDE - len(opp_cards)

        if needed > len(unrevealed):
            return True

        p_power = player_side.power
        p_sum = player_side.card_sum

        opp_key = tuple(sorted((c.value, c.color) for c in opp_cards))
        unrevealed_key = tuple((c.value, c.color) for c in unrevealed)
        return not _completion_can_beat(opp_key, unrevealed_key, needed, p_power, p_sum)

    def __repr__(self) -> str:
        tag = f"→P{self.claimed_by}" if self.claimed_by is not None else "?"
        return f"F{self.index}[{self.sides[0]} | {self.sides[1]}]{tag}"


class SchottenTottenState:
    """Complete mutable state for a Schotten Totten game."""

    def __init__(self, seed: Optional[int] = None) -> None:
        self.deck = Deck(seed=seed)
        self.hands: List[List[ClanCard]] = [[], []]
        self.frontiers: List[Frontier] = [Frontier(i) for i in range(NUM_FRONTIERS)]
        self.current_player_id: int = 0
        self.turn: int = 0
        self.winner: Optional[int] = None  # None, 0, 1, or -1 (draw)

        self._claim_pending: bool = False
        self._draw_pending: bool = False
        self._draw_player: int = -1
        self._public_pool_cache: Dict[int, Tuple[ClanCard, ...]] = {}
        self._public_pool_key_cache: Dict[int, Tuple[Tuple[int, str], ...]] = {}
        self._public_pool_mask_cache: Dict[int, int] = {}

        self._deal()

    def _deal(self) -> None:
        for _ in range(HAND_SIZE):
            for pid in (0, 1):
                card = self.deck.draw()
                if card:
                    self.hands[pid].append(card)

    # ------------------------------------------------------------------
    # Legal move generation
    # ------------------------------------------------------------------

    def legal_moves(self) -> List[Move]:
        if self._draw_pending:
            return []

        pid = self.current_player_id
        moves: List[Move] = []

        if self._claim_pending:
            for fi in self.claimable_frontiers(pid):
                moves.append(("CLAIM", fi))
            moves.append(("PASS_CLAIM",))
            return moves

        hand_len = len(self.hands[pid])
        frontiers = self.frontiers
        open_frontiers: List[int] = []
        for fi in range(NUM_FRONTIERS):
            f = frontiers[fi]
            if f.claimed_by is None and not f.sides[pid]._full:
                open_frontiers.append(fi)

        for ci in range(hand_len):
            for fi in open_frontiers:
                moves.append(("PLAY", ci, fi))

        # Claims normally happen after playing. If no PLAY is legal, expose
        # the claim phase directly so pending claims can still be resolved.
        if not moves:
            for fi in self.claimable_frontiers(pid):
                moves.append(("CLAIM", fi))
            if moves:
                if self.deck.is_empty:
                    return moves
                moves.append(("PASS_CLAIM",))

        return moves

    def claimable_frontiers(self, player_id: Optional[int] = None) -> List[int]:
        """Return currently legal claim frontier indexes for ``player_id``.

        Claim legality is resolved from public information only. The
        expensive unrevealed-pool construction is skipped unless a full
        side actually needs a public-completion proof.
        """

        pid = self.current_player_id if player_id is None else player_id
        opp = 1 - pid
        direct_claims: List[int] = []
        proof_needed: List[int] = []
        for fi, frontier in enumerate(self.frontiers):
            if frontier.claimed_by is not None:
                continue
            if not frontier.sides[pid]._full:
                continue
            if frontier.sides[opp]._full:
                if frontier.winner() == pid:
                    direct_claims.append(fi)
            else:
                proof_needed.append(fi)

        if not proof_needed:
            return direct_claims

        # Public helper: do not inspect deck order or opponent hand directly.
        unrevealed_mask = self.public_unrevealed_mask(pid)
        return direct_claims + [
            fi
            for fi in proof_needed
            if self.frontiers[fi].can_be_claimed_by_mask(pid, unrevealed_mask)
        ]

    def first_claimable_frontier(self, player_id: Optional[int] = None) -> Optional[int]:
        """Return one legal claim without allocating the full claim list."""

        pid = self.current_player_id if player_id is None else player_id
        opp = 1 - pid
        proof_needed: List[int] = []
        for fi, frontier in enumerate(self.frontiers):
            if frontier.claimed_by is not None:
                continue
            if not frontier.sides[pid]._full:
                continue
            if frontier.sides[opp]._full:
                if frontier.winner() == pid:
                    return fi
            else:
                proof_needed.append(fi)

        if not proof_needed:
            return None

        unrevealed_mask = self.public_unrevealed_mask(pid)
        for fi in proof_needed:
            if self.frontiers[fi].can_be_claimed_by_mask(pid, unrevealed_mask):
                return fi
        return None

    def adjacent_claim_pressure(
        self,
        player_id: int,
    ) -> Tuple[List[float], List[float], List[bool], List[bool]]:
        """Return adjacent-claim pressure for player and opponent.

        Pressure is public-only: it depends only on claimed frontiers, not
        hidden hands or deck order. A value of ``1.0`` means a player owns
        two frontiers in a live three-frontier window; ``0.35`` means one.
        The live flags mark frontiers that still belong to at least one
        unblocked adjacent-window path.
        """

        opp = 1 - player_id
        player_pressure = [0.0] * NUM_FRONTIERS
        opponent_pressure = [0.0] * NUM_FRONTIERS
        player_live = [False] * NUM_FRONTIERS
        opponent_live = [False] * NUM_FRONTIERS

        for owner, pressure, live in (
            (player_id, player_pressure, player_live),
            (opp, opponent_pressure, opponent_live),
        ):
            blocked_by = 1 - owner
            for window in FRONTIER_WINDOWS:
                blocked = False
                claimed = 0
                for fi in window:
                    claimed_by = self.frontiers[fi].claimed_by
                    if claimed_by == blocked_by:
                        blocked = True
                        break
                    if claimed_by == owner:
                        claimed += 1
                if blocked:
                    continue
                for fi in window:
                    live[fi] = True
                value = 1.0 if claimed == 2 else (0.35 if claimed == 1 else 0.0)
                if value <= 0.0:
                    continue
                for fi in window:
                    if value > pressure[fi]:
                        pressure[fi] = value

        return player_pressure, opponent_pressure, player_live, opponent_live

    def public_unrevealed_mask(self, viewer_pid: int) -> int:
        """Bitmask of cards that ``viewer_pid`` cannot see."""
        cached = self._public_pool_mask_cache.get(viewer_pid)
        if cached is not None:
            return cached

        seen_mask = 0
        for f in self.frontiers:
            for side in f.sides:
                for card in side.cards:
                    seen_mask |= CARD_KEY_TO_BIT[(card.value, card.color)]
        for card in self.hands[viewer_pid]:
            seen_mask |= CARD_KEY_TO_BIT[(card.value, card.color)]

        mask = ALL_CARDS_MASK & ~seen_mask
        self._public_pool_mask_cache[viewer_pid] = mask
        return mask

    def public_unrevealed_key(self, viewer_pid: int) -> Tuple[Tuple[int, str], ...]:
        """Hashable public unseen-card key for exact claim-proof hot paths."""
        cached = self._public_pool_key_cache.get(viewer_pid)
        if cached is not None:
            return cached

        mask = self.public_unrevealed_mask(viewer_pid)
        key = tuple(
            card_key
            for card_key in ALL_CARD_KEYS
            if mask & CARD_KEY_TO_BIT[card_key]
        )
        self._public_pool_key_cache[viewer_pid] = key
        return key

    def public_unrevealed_pool(self, viewer_pid: int) -> List[ClanCard]:
        """Cards that *viewer_pid* cannot see: opponent hand + remaining deck.

        Computed from public information: the full 54-card set minus cards
        visible on frontiers minus the viewer's own hand. The *content* of
        this list equals ``self.deck.cards + self.hands[1 - viewer_pid]``
        (same set of cards, different organisation), but we intentionally
        compute it via subtraction from all cards to make it explicit that
        no hidden channel is consulted.
        """
        cached = self._public_pool_cache.get(viewer_pid)
        if cached is not None:
            return list(cached)

        pool: List[ClanCard] = []
        for value, color in self.public_unrevealed_key(viewer_pid):
            pool.append(ClanCard(value, color))
        self._public_pool_cache[viewer_pid] = tuple(pool)
        return pool

    def legal_play_moves(self) -> List[Move]:
        """Only PLAY moves - cheaper than full legal_moves."""
        if self._draw_pending or self._claim_pending:
            return []

        pid = self.current_player_id
        moves: List[Move] = []
        frontiers = self.frontiers
        for ci in range(len(self.hands[pid])):
            for fi in range(NUM_FRONTIERS):
                f = frontiers[fi]
                if f.claimed_by is None and not f.sides[pid]._full:
                    moves.append(("PLAY", ci, fi))
        return moves

    # ------------------------------------------------------------------
    # Apply / Undo
    # ------------------------------------------------------------------

    def apply_move(self, move: Move) -> UndoToken:
        self._invalidate_public_pool_cache()
        pid = self.current_player_id
        kind = move[0]

        if kind == "PLAY":
            _, ci, fi = move
            card = self.hands[pid][ci]
            self.hands[pid].pop(ci)
            self.frontiers[fi].sides[pid].add_card(card)

            self._claim_pending = True
            self.turn += 1
            return ("PLAY", pid, self.turn - 1, card, ci, fi)

        elif kind == "DRAW":
            drawn_card: ClanCard = move[1]
            dp = self._draw_player
            self.deck.cards.remove(drawn_card)
            self.hands[dp].append(drawn_card)
            self._draw_pending = False
            self._draw_player = -1
            self.current_player_id = 1 - dp
            self._check_winner()
            return ("DRAW", dp, drawn_card)

        elif kind == "CLAIM":
            _, fi = move
            old_claim_pending = self._claim_pending
            self.frontiers[fi].claimed_by = pid
            self._claim_pending = True
            self._check_winner(resolve_no_moves=False)
            self.turn += 1
            return ("CLAIM", pid, self.turn - 1, fi, old_claim_pending)

        else:  # PASS_CLAIM
            old_turn = self.turn
            old_claim_pending = self._claim_pending
            self._claim_pending = False
            self.turn += 1
            if not self.deck.is_empty:
                self._draw_pending = True
                self._draw_player = pid
            else:
                self.current_player_id = 1 - pid
                self._check_winner()
            return ("PASS_CLAIM", pid, old_turn, old_claim_pending)

    def undo_move(self, token: UndoToken) -> None:
        self._invalidate_public_pool_cache()
        kind = token[0]
        self.winner = None

        if kind == "PLAY":
            _, pid, old_turn, card, ci, fi = token
            self.turn = old_turn
            self.current_player_id = pid
            self._claim_pending = False
            self._draw_pending = False
            self._draw_player = -1
            self.frontiers[fi].sides[pid].remove_card(card)
            self.hands[pid].insert(ci, card)

        elif kind == "DRAW":
            _, dp, drawn_card = token
            self.hands[dp].remove(drawn_card)
            self.deck.cards.append(drawn_card)
            self._claim_pending = False
            self._draw_pending = True
            self._draw_player = dp
            self.current_player_id = dp

        elif kind == "CLAIM":
            pid = token[1]
            self.turn = token[2]
            fi = token[3]
            old_claim_pending = token[4]
            self.current_player_id = pid
            self._claim_pending = old_claim_pending
            self._draw_pending = False
            self._draw_player = -1
            self.frontiers[fi].claimed_by = None

        else:  # PASS_CLAIM
            _, pid, old_turn, old_claim_pending = token
            self.turn = old_turn
            self.current_player_id = pid
            self._claim_pending = old_claim_pending
            self._draw_pending = False
            self._draw_player = -1

    def _invalidate_public_pool_cache(self) -> None:
        self._public_pool_cache.clear()
        self._public_pool_key_cache.clear()
        self._public_pool_mask_cache.clear()

    # ------------------------------------------------------------------
    # Win detection
    # ------------------------------------------------------------------

    def _check_winner(self, resolve_no_moves: bool = True) -> None:
        frontiers = self.frontiers
        for pid in (0, 1):
            count = 0
            run = 0
            max_run = 0
            for fi in range(NUM_FRONTIERS):
                if frontiers[fi].claimed_by == pid:
                    count += 1
                    run += 1
                    if run > max_run:
                        max_run = run
                else:
                    run = 0
            if count >= WIN_TOTAL or max_run >= WIN_ADJACENT:
                self.winner = pid
                return

        if resolve_no_moves:
            self._advance_past_players_without_moves()

    def _player_has_legal_moves(self, player_id: int) -> bool:
        current = self.current_player_id
        self.current_player_id = player_id
        try:
            return bool(self.legal_moves())
        finally:
            self.current_player_id = current

    def _advance_past_players_without_moves(self) -> None:
        """Auto-pass deck-empty turns that have no legal actions.

        Once the deck is empty, a player can be unable to PLAY while the
        opponent still has pending CLAIM actions. CLAIM is an explicit action,
        so the game should continue with the opponent instead of ending as a
        draw immediately.
        """
        if (
            self.winner is not None
            or self._draw_pending
            or self._claim_pending
            or not self.deck.is_empty
        ):
            return
        if self.legal_moves():
            return

        other = 1 - self.current_player_id
        if self._player_has_legal_moves(other):
            self.current_player_id = other
        else:
            self.winner = -1

    @property
    def is_over(self) -> bool:
        return self.winner is not None

    def copy(self) -> SchottenTottenState:
        s = SchottenTottenState.__new__(SchottenTottenState)
        s.deck = Deck.__new__(Deck)
        s.deck.cards = list(self.deck.cards)
        s.hands = [list(h) for h in self.hands]
        s.frontiers = []
        for f in self.frontiers:
            nf = Frontier.__new__(Frontier)
            nf.index = f.index
            nf.claimed_by = f.claimed_by
            s0 = Side.__new__(Side)
            s0.cards = list(f.sides[0].cards)
            s0.power = f.sides[0].power
            s0.card_sum = f.sides[0].card_sum
            s0._full = f.sides[0]._full
            s0._key = f.sides[0]._key
            s1 = Side.__new__(Side)
            s1.cards = list(f.sides[1].cards)
            s1.power = f.sides[1].power
            s1.card_sum = f.sides[1].card_sum
            s1._full = f.sides[1]._full
            s1._key = f.sides[1]._key
            nf.sides = (s0, s1)
            s.frontiers.append(nf)
        s.current_player_id = self.current_player_id
        s.turn = self.turn
        s.winner = self.winner
        s._claim_pending = self._claim_pending
        s._draw_pending = self._draw_pending
        s._draw_player = self._draw_player
        s._public_pool_cache = dict(self._public_pool_cache)
        s._public_pool_key_cache = dict(self._public_pool_key_cache)
        s._public_pool_mask_cache = dict(self._public_pool_mask_cache)
        return s

    def determinize(
        self, viewer_pid: int, rng: Optional[random.Random] = None
    ) -> "SchottenTottenState":
        """Return a copy with hidden info (opp hand + deck order) resampled.

        Invariants preserved for *viewer_pid*:
          * own hand (identity, not just size)
          * frontier contents and claims
          * all public counters (turn, current_player, draw-pending flag)
          * opponent hand size
          * deck size

        Resampled uniformly from the public unrevealed pool:
          * opponent's hand contents
          * deck contents and order

        Using this in agent search is what prevents cheating on
        imperfect-information games. See README § "Imperfect-Information
        Policy" and ``Game.sample_determinization``.
        """
        if rng is None:
            rng = random.Random()
        s = self.copy()
        pool = s.public_unrevealed_pool(viewer_pid)
        opp = 1 - viewer_pid
        opp_hand_size = len(s.hands[opp])
        deck_size = len(s.deck.cards)
        if opp_hand_size + deck_size != len(pool):
            # The public pool must equal (opp hand + deck) by construction.
            # If this invariant ever fails it's a bug in public_unrevealed_pool
            # or in state tracking — refuse to proceed silently.
            raise RuntimeError(
                f"Determinization invariant broken: pool={len(pool)} "
                f"vs opp_hand={opp_hand_size} + deck={deck_size}"
            )
        shuffled = list(pool)
        rng.shuffle(shuffled)
        s.hands[opp] = shuffled[:opp_hand_size]
        s.deck.cards = shuffled[opp_hand_size:]
        return s


@lru_cache(maxsize=65_536)
def _completion_can_beat(
    opp_key: Tuple[Tuple[int, str], ...],
    unrevealed_key: Tuple[Tuple[int, str], ...],
    needed: int,
    player_power: int,
    player_sum: int,
) -> bool:
    """Return whether any public completion can beat the full player side."""

    if needed <= 0:
        o_power, o_sum = combination_power(opp_key)
        return o_power > player_power or (o_power == player_power and o_sum > player_sum)

    return _completion_can_beat_mask(
        opp_key,
        _cards_mask(unrevealed_key),
        needed,
        player_power,
        player_sum,
    )


@lru_cache(maxsize=65_536)
def _completion_can_beat_mask(
    opp_key: Tuple[Tuple[int, str], ...],
    unrevealed_mask: int,
    needed: int,
    player_power: int,
    player_sum: int,
) -> bool:
    """Mask-based exact claim proof for the hot path."""

    if needed <= 0:
        o_power, o_sum = combination_power(opp_key)
        return o_power > player_power or (o_power == player_power and o_sum > player_sum)

    if len(opp_key) + needed == CARDS_PER_SIDE:
        # With no opposing cards, materialising and sorting every one of the
        # 24,804 theoretical triples creates a large first-claim latency. Scan
        # only publicly available triples and stop at the first refutation.
        if not opp_key:
            unrevealed_key = _mask_to_card_keys(unrevealed_mask)
            for full_key in combinations(unrevealed_key, CARDS_PER_SIDE):
                o_power, o_sum = combination_power(full_key)
                if o_power > player_power or (
                    o_power == player_power and o_sum > player_sum
                ):
                    return True
            return False
        for power, card_sum, missing_mask in _completion_candidates(opp_key):
            if power < player_power or (power == player_power and card_sum <= player_sum):
                break
            if missing_mask & unrevealed_mask == missing_mask:
                return True
        return False

    # Defensive fallback for malformed synthetic states.
    unrevealed_key = _mask_to_card_keys(unrevealed_mask)
    for completion in combinations(unrevealed_key, needed):
        full_key = opp_key
        for card_key in completion:
            full_key = append_card_tuple_to_key(full_key, card_key)
        o_power, o_sum = combination_power(full_key)
        if o_power > player_power or (o_power == player_power and o_sum > player_sum):
            return True
    return False


@lru_cache(maxsize=512)
def _cards_mask(card_keys: Tuple[Tuple[int, str], ...]) -> int:
    """Return a bitmask for canonical Schotten clan-card keys."""

    mask = 0
    for card_key in card_keys:
        mask |= CARD_KEY_TO_BIT[card_key]
    return mask


@lru_cache(maxsize=512)
def _mask_card_count(mask: int) -> int:
    return bin(mask).count("1")


@lru_cache(maxsize=512)
def _mask_to_card_keys(mask: int) -> Tuple[Tuple[int, str], ...]:
    return tuple(card_key for card_key in ALL_CARD_KEYS if mask & CARD_KEY_TO_BIT[card_key])


@lru_cache(maxsize=256)
def _completion_candidates(
    opp_key: Tuple[Tuple[int, str], ...],
) -> Tuple[CompletionCandidate, ...]:
    """Exact full-side completions containing ``opp_key``, best first.

    Build only the requested partial side. The former global index eagerly
    expanded every partial of all 24,804 three-card combinations on the first
    claim proof, creating a large first-turn latency and permanent dictionary.
    Claim checks repeatedly use a small set of public partials, so this lazy
    LRU has the same exact answers with much lower startup and memory cost.
    """

    needed = CARDS_PER_SIDE - len(opp_key)
    if needed < 0:
        return ()
    if needed == 0:
        power, card_sum = combination_power(opp_key)
        return ((power, card_sum, 0),)

    occupied = set(opp_key)
    available = tuple(card for card in ALL_CARD_KEYS if card not in occupied)
    candidates: List[CompletionCandidate] = []
    for missing in combinations(available, needed):
        full_key = opp_key
        missing_mask = 0
        for card_key in missing:
            full_key = append_card_tuple_to_key(full_key, card_key)
            missing_mask |= CARD_KEY_TO_BIT[card_key]
        power, card_sum = combination_power(full_key)
        candidates.append((power, card_sum, missing_mask))
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return tuple(candidates)
