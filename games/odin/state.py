"""
Game state for Odin.

Odin is a climbing/shedding card game for 2-6 players. Players try to
empty their hand (or achieve a uniform hand) before opponents. Points
are penalties — lowest score wins when someone exceeds the limit.

State machine:
  PLAY_OR_PASS → (play with old table cards) → KEEP → PLAY_OR_PASS
  PLAY_OR_PASS → (pass / play with no old cards) → PLAY_OR_PASS
  PLAY_OR_PASS → (trick end) → [uniform check] → PLAY_OR_PASS or new round
  Any → [round end] → [score check] → GAME_OVER or DEALING
  DEALING → (chance nodes deal cards) → PLAY_OR_PASS

Chance model:
    When a new round starts (after scoring), the state enters DEALING
    phase. Each card dealt from a fresh deck is an explicit chance node
    — Nature picks a card with uniform probability from the remaining
    cards. Cards are dealt round-robin to players. After all cards are
    dealt, hands are sorted and play begins.
    The initial deal at game start is pre-resolved (seeded).
"""

from __future__ import annotations

import random
from enum import Enum
from typing import Any

from games.odin.cards import (
    HAND_SIZE,
    Card,
    combined_value,
    is_uniform,
    make_deck,
    valid_plays,
)

DEFAULT_POINT_LIMIT = 15

Move = tuple[Any, ...]
UndoToken = dict[str, Any]


class Phase(Enum):
    PLAY_OR_PASS = "play_or_pass"
    KEEP = "keep"
    DEALING = "dealing"
    GAME_OVER = "game_over"


class OdinState:
    """Complete mutable state for an Odin game."""

    def __init__(
        self,
        num_players: int = 2,
        point_limit: int = DEFAULT_POINT_LIMIT,
        seed: int | None = None,
    ) -> None:
        if num_players < 2 or num_players > 6:
            raise ValueError("Odin supports 2-6 players")

        self.num_players = num_players
        self.point_limit = point_limit
        self._rng = random.Random(seed)

        self.scores: list[int] = [0] * num_players
        self.round_num: int = 0
        self.turn: int = 0
        self.phase = Phase.PLAY_OR_PASS

        # Per-round state
        self.hands: list[list[Card]] = [[] for _ in range(num_players)]
        self.known_hands: list[set[Card]] = [set() for _ in range(num_players)]
        self.table: list[Card] = []
        self.table_value: int = 0
        self.discard_pile: list[Card] = []
        self.current_player: int = 0
        self.hand_starter = 0
        self.consecutive_passes: int = 0
        self.last_player: int | None = None
        self.round_winner: int | None = None

        # KEEP phase state
        self.pending_old_cards: list[Card] = []

        # DEALING phase state (chance nodes)
        self._deal_deck: list[Card] = []
        self._dealing_index: int = 0
        self._total_to_deal: int = 0

        self._deal_round()

    # ------------------------------------------------------------------
    # Round management
    # ------------------------------------------------------------------

    def _deal_round(self) -> None:
        """Shuffle and deal a new round (initial deal only — pre-resolved)."""
        deck = make_deck()
        self._rng.shuffle(deck)
        self.hands = [[] for _ in range(self.num_players)]
        for _i in range(HAND_SIZE):
            for pid in range(self.num_players):
                if deck:
                    self.hands[pid].append(deck.pop())
        for h in self.hands:
            h.sort()
        self.table = []
        self.table_value = 0
        self.discard_pile = []
        self.consecutive_passes = 0
        self.last_player = None
        self.round_winner = None
        self.pending_old_cards = []
        self.phase = Phase.PLAY_OR_PASS
        self.round_num += 1

        self.hand_starter = self._rng.randrange(self.num_players)
        self.current_player = self.hand_starter

        self._check_trick_start_win()

    def _start_dealing(self) -> None:
        """Enter DEALING phase for a new round via chance nodes."""
        self.hand_starter = self._next_player(self.hand_starter)
        self.current_player = self.hand_starter
        self._deal_deck = make_deck()
        self.hands = [[] for _ in range(self.num_players)]
        self.known_hands = [set() for _ in range(self.num_players)]
        self.table = []
        self.table_value = 0
        self.discard_pile = []
        self.consecutive_passes = 0
        self.last_player = None
        self.round_winner = None
        self.pending_old_cards = []
        self.round_num += 1
        self._dealing_index = 0
        self._total_to_deal = HAND_SIZE * self.num_players
        self.phase = Phase.DEALING

    def _finish_dealing(self) -> None:
        """All cards dealt via chance nodes — sort hands and begin play."""
        for h in self.hands:
            h.sort()
        self._deal_deck = []
        self._dealing_index = 0
        self._total_to_deal = 0
        self.phase = Phase.PLAY_OR_PASS
        self._check_trick_start_win()

    def _check_trick_start_win(self) -> None:
        """Only the player entitled to lead can finish with a uniform hand."""
        pid = self.current_player
        if self.hands[pid] and is_uniform(self.hands[pid]):
            self._end_round(pid)

    def _end_round(self, winner_pid: int) -> None:
        """Score the round and possibly start a new one."""
        self.round_winner = winner_pid
        for pid in range(self.num_players):
            if pid != winner_pid:
                self.scores[pid] += len(self.hands[pid])

        if any(s >= self.point_limit for s in self.scores):
            self.phase = Phase.GAME_OVER
        else:
            self._start_dealing()

    def _end_trick(self) -> None:
        """All passed except last player. Clear table, start new trick."""
        self.discard_pile.extend(self.table)
        self.table = []
        self.table_value = 0
        self.consecutive_passes = 0

        if self.last_player is not None:
            self.current_player = self.last_player
        self.last_player = None

        self._check_trick_start_win()

    # ------------------------------------------------------------------
    # Current player
    # ------------------------------------------------------------------

    def _next_player(self, pid: int) -> int:
        return (pid + 1) % self.num_players

    def _advance_player(self) -> None:
        self.current_player = self._next_player(self.current_player)

    # ------------------------------------------------------------------
    # Legal moves
    # ------------------------------------------------------------------

    def legal_moves(self) -> list[Move]:
        if self.phase == Phase.GAME_OVER:
            return []

        if self.phase == Phase.DEALING:
            return []

        if self.phase == Phase.KEEP:
            return [("KEEP", card) for card in self.pending_old_cards]

        # PLAY_OR_PASS
        moves: list[Move] = []
        hand = self.hands[self.current_player]
        table_count = len(self.table)

        plays = valid_plays(hand, table_count, self.table_value)
        for combo in plays:
            moves.append(("PLAY", combo))

        if table_count > 0 or not moves:
            moves.append(("PASS",))

        return moves

    # ------------------------------------------------------------------
    # Apply / Undo
    # ------------------------------------------------------------------

    def apply_move(self, move: Move) -> UndoToken:
        if self.phase == Phase.DEALING:
            legal = (
                isinstance(move, tuple)
                and len(move) == 2
                and move[0] == "DEAL"
                and move[1] in self._deal_deck
            )
        else:
            legal = move in self.legal_moves()
        if not legal:
            raise ValueError(f"Illegal Odin move: {move!r}")
        known = [set(cards) for cards in self.known_hands]
        undo = self._apply_move(move)
        undo["known_hands"] = known
        return undo

    def _apply_move(self, move: Move) -> UndoToken:
        kind = move[0]

        if kind == "PASS":
            return self._apply_pass()
        elif kind == "PLAY":
            return self._apply_play(move[1])
        elif kind == "KEEP":
            return self._apply_keep(move[1])
        elif kind == "DEAL":
            return self._apply_deal(move[1])
        return {"type": "NOOP"}

    def _apply_deal(self, card: Card) -> UndoToken:
        """Handle a DEAL chance action: add card to the appropriate player's hand."""
        undo: UndoToken = {
            "type": "DEAL",
            "card": card,
            "deck_index": self._deal_deck.index(card),
            "dealing_index": self._dealing_index,
            "old_phase": self.phase,
            "snapshot": None,
        }

        self._deal_deck.remove(card)
        target_pid = self._dealing_index % self.num_players
        self.hands[target_pid].append(card)
        self._dealing_index += 1

        if self._dealing_index >= self._total_to_deal:
            undo["snapshot"] = self._snapshot()
            self._finish_dealing()
            undo["dealing_finished"] = True
        else:
            undo["dealing_finished"] = False

        return undo

    def _apply_pass(self) -> UndoToken:
        undo: UndoToken = {
            "type": "PASS",
            "old_player": self.current_player,
            "old_passes": self.consecutive_passes,
            "old_turn": self.turn,
            "trick_ended": False,
            "snapshot": None,
        }

        self.consecutive_passes += 1
        self.turn += 1

        if self.consecutive_passes >= self.num_players - 1 and self.last_player is not None:
            undo["trick_ended"] = True
            undo["snapshot"] = self._snapshot()
            self._end_trick()
        else:
            self._advance_player()

        return undo

    def _apply_play(self, cards: tuple[Card, ...]) -> UndoToken:
        pid = self.current_player
        hand = self.hands[pid]
        old_table = list(self.table)

        undo: UndoToken = {
            "type": "PLAY",
            "player_id": pid,
            "cards": cards,
            "old_table": old_table,
            "old_table_value": self.table_value,
            "old_passes": self.consecutive_passes,
            "old_player": self.current_player,
            "old_last_player": self.last_player,
            "old_turn": self.turn,
            "old_phase": self.phase,
            "auto_kept": None,
            "auto_discarded": None,
            "snapshot": None,
        }

        for card in cards:
            hand.remove(card)
            self.known_hands[pid].discard(card)

        self.table = list(cards)
        self.table_value = combined_value(list(cards))
        self.consecutive_passes = 0
        self.last_player = pid
        self.turn += 1

        if not hand:
            undo["snapshot"] = self._snapshot()
            self._end_round(pid)
            return undo

        if old_table:
            if len(old_table) == 1:
                kept = old_table[0]
                hand.append(kept)
                self.known_hands[pid].add(kept)
                hand.sort()
                undo["auto_kept"] = kept
            else:
                self.pending_old_cards = old_table
                self.phase = Phase.KEEP
                return undo

        self._advance_player()

        return undo

    def _apply_keep(self, card: Card) -> UndoToken:
        pid = self.current_player
        hand = self.hands[pid]

        remaining = list(self.pending_old_cards)
        remaining.remove(card)
        discarded = remaining

        undo: UndoToken = {
            "type": "KEEP",
            "player_id": pid,
            "kept": card,
            "discarded": discarded,
            "old_pending": list(self.pending_old_cards),
            "old_turn": self.turn,
            "old_phase": self.phase,
        }

        hand.append(card)
        self.known_hands[pid].add(card)
        hand.sort()
        self.discard_pile.extend(discarded)
        self.pending_old_cards = []
        self.phase = Phase.PLAY_OR_PASS
        self.turn += 1

        self._advance_player()
        return undo

    def undo_move(self, undo: UndoToken) -> None:
        self._undo_move(undo)
        self.known_hands = [set(cards) for cards in undo["known_hands"]]

    def _undo_move(self, undo: UndoToken) -> None:
        kind = undo["type"]

        if kind == "DEAL":
            card = undo["card"]
            if undo.get("dealing_finished"):
                self._restore_snapshot(undo["snapshot"])

            target_pid = undo["dealing_index"] % self.num_players
            if card in self.hands[target_pid]:
                self.hands[target_pid].remove(card)
            self._deal_deck.insert(undo["deck_index"], card)
            self._dealing_index = undo["dealing_index"]
            self.phase = undo["old_phase"]
            return

        if undo.get("snapshot"):
            self._restore_snapshot(undo["snapshot"])

        if kind == "PASS":
            if not undo["trick_ended"]:
                self.current_player = undo["old_player"]
            self.consecutive_passes = undo["old_passes"]
            self.turn = undo["old_turn"]

        elif kind == "PLAY":
            pid = undo["player_id"]
            hand = self.hands[pid]

            if undo.get("auto_kept"):
                hand.remove(undo["auto_kept"])

            for card in undo["cards"]:
                hand.append(card)
            hand.sort()

            self.table = undo["old_table"]
            self.table_value = undo["old_table_value"]
            self.consecutive_passes = undo["old_passes"]
            self.current_player = undo["old_player"]
            self.last_player = undo["old_last_player"]
            self.turn = undo["old_turn"]
            self.phase = undo["old_phase"]
            self.pending_old_cards = []

        elif kind == "KEEP":
            pid = undo["player_id"]
            self.current_player = pid
            hand = self.hands[pid]

            hand.remove(undo["kept"])
            for card in undo["discarded"]:
                if card in self.discard_pile:
                    self.discard_pile.remove(card)

            self.pending_old_cards = undo["old_pending"]
            self.turn = undo["old_turn"]
            self.phase = undo["old_phase"]

    # ------------------------------------------------------------------
    # Snapshots for complex transitions (trick end, round end)
    # ------------------------------------------------------------------

    def _snapshot(self) -> dict[str, Any]:
        return {
            "hands": [list(h) for h in self.hands],
            "known_hands": [set(cards) for cards in self.known_hands],
            "table": list(self.table),
            "table_value": self.table_value,
            "discard_pile": list(self.discard_pile),
            "current_player": self.current_player,
            "hand_starter": self.hand_starter,
            "consecutive_passes": self.consecutive_passes,
            "last_player": self.last_player,
            "round_winner": self.round_winner,
            "pending_old_cards": list(self.pending_old_cards),
            "scores": list(self.scores),
            "round_num": self.round_num,
            "phase": self.phase,
            "rng_state": self._rng.getstate(),
            "deal_deck": list(self._deal_deck),
            "dealing_index": self._dealing_index,
            "total_to_deal": self._total_to_deal,
        }

    def _restore_snapshot(self, snap: dict[str, Any]) -> None:
        self.hands = [list(h) for h in snap["hands"]]
        self.known_hands = [set(cards) for cards in snap["known_hands"]]
        self.table = list(snap["table"])
        self.table_value = snap["table_value"]
        self.discard_pile = list(snap["discard_pile"])
        self.current_player = snap["current_player"]
        self.hand_starter = snap["hand_starter"]
        self.consecutive_passes = snap["consecutive_passes"]
        self.last_player = snap["last_player"]
        self.round_winner = snap["round_winner"]
        self.pending_old_cards = list(snap["pending_old_cards"])
        self.scores = list(snap["scores"])
        self.round_num = snap["round_num"]
        self.phase = snap["phase"]
        self._rng.setstate(snap["rng_state"])
        self._deal_deck = list(snap["deal_deck"])
        self._dealing_index = snap["dealing_index"]
        self._total_to_deal = snap["total_to_deal"]

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def is_over(self) -> bool:
        return self.phase == Phase.GAME_OVER

    @property
    def winner(self) -> int | None:
        """Player with fewest points (lowest score wins)."""
        winners = self.winners
        if len(winners) != 1:
            return None
        return winners[0]

    @property
    def winners(self) -> tuple[int, ...]:
        """Every player tied for the lowest final penalty score."""
        if not self.is_over:
            return ()
        min_score = min(self.scores)
        return tuple(pid for pid, score in enumerate(self.scores) if score == min_score)

    def copy(self) -> OdinState:
        s = OdinState.__new__(OdinState)
        s.num_players = self.num_players
        s.point_limit = self.point_limit
        s._rng = random.Random()
        s._rng.setstate(self._rng.getstate())
        s.scores = list(self.scores)
        s.round_num = self.round_num
        s.turn = self.turn
        s.phase = self.phase
        s.hands = [list(h) for h in self.hands]
        s.known_hands = [set(cards) for cards in self.known_hands]
        s.table = list(self.table)
        s.table_value = self.table_value
        s.discard_pile = list(self.discard_pile)
        s.current_player = self.current_player
        s.hand_starter = self.hand_starter
        s.consecutive_passes = self.consecutive_passes
        s.last_player = self.last_player
        s.round_winner = self.round_winner
        s.pending_old_cards = list(self.pending_old_cards)
        s._deal_deck = list(self._deal_deck)
        s._dealing_index = self._dealing_index
        s._total_to_deal = self._total_to_deal
        return s

    def determinize(
        self,
        viewer_pid: int,
        rng: random.Random | None = None,
    ) -> OdinState:
        """Return a copy with other players' hands and the deal-deck resampled.

        Public info from *viewer_pid*'s perspective (preserved exactly):
          * own hand contents
          * table, discard_pile, pending_old_cards
          * all players' hand sizes
          * scores, round_num, turn, phase, current_player,
            consecutive_passes, last_player, round_winner
          * size of ``_deal_deck``

        Resampled uniformly from the unseen pool:
          * other players' hand CONTENTS (sizes preserved)
          * ``_deal_deck`` contents (size preserved)

        Unseen pool = full 54-card deck minus my hand minus all publicly
        visible cards (table, discard_pile, pending_old_cards).
        """
        if rng is None:
            rng = random.Random()
        s = self.copy()

        full_deck = make_deck()  # list[Card] with 54 entries
        seen: set = set()
        for c in s.hands[viewer_pid]:
            seen.add(c)
        for c in s.table:
            seen.add(c)
        for c in s.discard_pile:
            seen.add(c)
        for c in s.pending_old_cards:
            seen.add(c)
        for known in s.known_hands:
            seen.update(known)

        unseen = [c for c in full_deck if c not in seen]
        rng.shuffle(unseen)

        # Partition the unseen pool: other-player hands (sizes preserved)
        # + deal-deck (size preserved) + "burned" leftover cards that this
        # round's setup discarded. Burned cards are never referenced by
        # apply_move, so they simply stay out of the state.
        cursor = 0
        for pid in range(s.num_players):
            if pid == viewer_pid:
                continue
            known = s.known_hands[pid]
            size = len(s.hands[pid]) - len(known)
            if size < 0 or not known.issubset(s.hands[pid]):
                raise ValueError("Invalid public Odin hand knowledge")
            s.hands[pid] = sorted(known) + unseen[cursor : cursor + size]
            cursor += size
            s.hands[pid].sort()

        deal_size = len(s._deal_deck)
        s._deal_deck = unseen[cursor : cursor + deal_size]
        # cards beyond cursor+deal_size are the burned remainder

        return s
