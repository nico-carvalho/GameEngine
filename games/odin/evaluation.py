"""
Heuristic evaluation for Odin.

Five components assess an Odin position for a given player:

1. card_count      (0.40) — fewer cards in hand = closer to winning
2. hand_uniformity (0.25) — proximity to a trick-start win
3. playability     (0.15) — variety of legal play options available
4. score_advantage (0.10) — relative cumulative score (lower is better)
5. high_cards      (0.10) — average card value for beating table values

All components return [-1, 1]; the final value is a weighted sum clamped
to [-1, 1].  Weights are tunable via the genetic optimizer.
"""

from __future__ import annotations

from typing import Any

from games.odin.cards import (
    Card,
    _valid_plays_cached,
    is_uniform,
)
from games.odin.state import OdinState, Phase

DEFAULT_WEIGHTS: dict[str, float] = {
    "card_count": 0.40,
    "hand_uniformity": 0.25,
    "playability": 0.15,
    "score_advantage": 0.10,
    "high_cards": 0.10,
}


def _card_count_score(
    hand: list[Card], num_players: int, all_hands: list[list[Card]], pid: int
) -> float:
    """Fewer cards ⇒ higher score."""
    my_count = len(hand)
    if my_count == 0:
        return 1.0
    others = [len(h) for i, h in enumerate(all_hands) if i != pid]
    if not others:
        return 0.0
    avg_others = sum(others) / len(others)
    diff = avg_others - my_count
    return max(-1.0, min(1.0, diff / 5.0))


def _hand_uniformity_score(hand: list[Card]) -> float:
    """How close the hand is to being all-same-color or all-same-value.

    Returns 1.0 for a uniform hand, scaled down otherwise.
    """
    if len(hand) <= 1:
        return 1.0
    if is_uniform(hand):
        return 1.0

    n = len(hand)
    color_counts: dict[int, int] = {}
    value_counts: dict[int, int] = {}
    for c in hand:
        color_counts[c[1]] = color_counts.get(c[1], 0) + 1
        value_counts[c[0]] = value_counts.get(c[0], 0) + 1
    max_group = max(max(color_counts.values()), max(value_counts.values()))
    return (max_group / n) * 2 - 1


def _playability_score(hand: list[Card], table_count: int, table_value: int) -> float:
    """Number of valid plays available, normalized.

    Shares the ``_valid_plays_cached`` LRU with ``valid_plays`` itself,
    so both the enumeration path (legal_actions) and the heuristic's
    playability feature hit the same cache entries. A single
    (hand, table) triple thus costs one enumeration per game state no
    matter how many of these code paths evaluate it.
    """
    n_plays = len(_valid_plays_cached(frozenset(hand), table_count, table_value))
    return max(-1.0, min(1.0, (n_plays - 3) / 6.0))


def _score_advantage(scores: list[int], pid: int) -> float:
    """Lower cumulative score is better in Odin."""
    if all(s == 0 for s in scores):
        return 0.0
    my_score = scores[pid]
    avg_score = sum(scores) / len(scores)
    diff = avg_score - my_score  # positive = I'm doing better
    return max(-1.0, min(1.0, diff / 10.0))


def _high_cards_score(hand: list[Card]) -> float:
    """Average card value (higher lets you beat more tables)."""
    if not hand:
        return 0.0
    avg = sum(c[0] for c in hand) / len(hand)
    return max(-1.0, min(1.0, (avg - 5.0) / 4.0))


def evaluate(
    state: Any,
    player_id: int,
    weights: dict[str, float] | None = None,
) -> float:
    """Evaluate an Odin state for the given player.

    Returns a float in [-1, 1] where higher is better for player_id.
    """
    w = weights or DEFAULT_WEIGHTS

    if state.is_over:
        if player_id in state.winners:
            if len(state.winners) > 1:
                return 0.0
            return 1.0
        return -1.0

    hand = state.hands[player_id]
    table_count = len(state.table)
    table_value = state.table_value

    raw = 0.0
    if w.get("card_count", 0.0):
        raw += w["card_count"] * _card_count_score(
            hand,
            state.num_players,
            state.hands,
            player_id,
        )
    if w.get("hand_uniformity", 0.0):
        raw += w["hand_uniformity"] * _hand_uniformity_score(hand)
    if w.get("playability", 0.0):
        raw += w["playability"] * _playability_score(
            hand,
            table_count,
            table_value,
        )
    if w.get("score_advantage", 0.0):
        raw += w["score_advantage"] * _score_advantage(state.scores, player_id)
    if w.get("high_cards", 0.0):
        raw += w["high_cards"] * _high_cards_score(hand)
    return max(-1.0, min(1.0, raw))


def evaluate_search(state: OdinState, player_id: int) -> float:
    """Value search leaves across rounds on a consistent penalty scale.

    A recorded penalty and a remaining hand card have the same marginal scale.
    During DEALING, partial hands are neutral rather than artificial empty-hand
    wins. The ordinary heuristic evaluator and its custom weights stay separate.
    """
    if state.is_over:
        return evaluate(state, player_id)
    hand_value = 0.0
    if state.phase != Phase.DEALING:
        hand_value = evaluate(state, player_id) - (
            DEFAULT_WEIGHTS["score_advantage"] * _score_advantage(state.scores, player_id)
        )
    other_scores = [score for pid, score in enumerate(state.scores) if pid != player_id]
    advantage = sum(other_scores) / len(other_scores) - state.scores[player_id]
    value = hand_value + DEFAULT_WEIGHTS["card_count"] * advantage / 5.0
    return max(-1.0, min(1.0, value))
