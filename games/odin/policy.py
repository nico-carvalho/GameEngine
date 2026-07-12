"""Public-information policy scoring helpers for Odin.

The helpers in this module are shared by rollout policy and IS-PUCT priors.
They inspect only the acting player's hand plus public table/phase data.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Iterable

from games.odin.cards import (
    NUM_COLORS,
    NUM_VALUES,
    Card,
    _combined_value_cached,
)
from games.odin.state import Move, OdinState


def group_counts(cards: Iterable[Card]) -> tuple[list[int], list[int]]:
    color_counts = [0] * NUM_COLORS
    value_counts = [0] * (NUM_VALUES + 1)
    for value, color in cards:
        color_counts[color] += 1
        value_counts[value] += 1
    return color_counts, value_counts


def structure_score_from_counts(
    color_counts: list[int],
    value_counts: list[int],
    hand_len: int,
) -> float:
    return _structure_score_from_signature(
        tuple(color_counts), tuple(value_counts), hand_len
    )


@lru_cache(maxsize=4096)
def _structure_score_from_signature(
    color_counts: tuple[int, ...],
    value_counts: tuple[int, ...],
    hand_len: int,
) -> float:
    if hand_len == 0:
        return 2.0
    best_group = max(max(color_counts), max(value_counts))
    low_cards_total = 0
    for value in range(1, NUM_VALUES + 1):
        low_cards_total += (NUM_VALUES + 1 - value) * value_counts[value]
    low_cards = low_cards_total / (NUM_VALUES * hand_len)
    return best_group / hand_len + 0.15 * low_cards


def is_uniform_from_counts(
    color_counts: list[int],
    value_counts: list[int],
    hand_len: int,
) -> bool:
    return hand_len == 0 or max(max(color_counts), max(value_counts)) == hand_len


def structure_score(hand: Iterable[Card]) -> float:
    cards = tuple(hand)
    return _structure_score_for_hand(frozenset(cards))


@lru_cache(maxsize=4096)
def _structure_score_for_hand(cards: frozenset[Card]) -> float:
    color_counts, value_counts = group_counts(cards)
    return structure_score_from_counts(color_counts, value_counts, len(cards))


def policy_prior_scores(
    state: OdinState,
    player_id: int,
    actions: list[Move],
) -> dict[Move, float]:
    """Score legal actions for Odin IS-PUCT priors.

    Prefer efficient shedding and preserving hand structure over simply
    playing the highest available value.
    """
    hand = list(state.hands[player_id])
    base_color_counts, base_value_counts = group_counts(hand)
    current_structure = structure_score_from_counts(
        base_color_counts, base_value_counts, len(hand)
    )
    has_play = any(action[0] == "PLAY" for action in actions)

    scores: dict[Move, float] = {}
    for action in actions:
        kind = action[0]
        if kind == "PASS":
            score = 0.95 if not has_play else 0.15 + 0.25 * current_structure
            if not state.table:
                score *= 0.5
            scores[action] = score
            continue

        if kind == "KEEP":
            card = action[1]
            kept = [held for held in hand if held not in state.pending_old_cards]
            kept.append(card)
            scores[action] = (
                0.75
                + structure_score(kept)
                + 0.15 * (NUM_VALUES + 1 - card[0]) / NUM_VALUES
            )
            continue

        combo = action[1]
        combo_len = len(combo)
        value = _combined_value_cached(tuple(card[0] for card in combo))
        color_counts = base_color_counts.copy()
        value_counts = base_value_counts.copy()
        remaining_len = max(0, len(hand) - combo_len)
        for card in combo:
            color_counts[card[1]] -= 1
            value_counts[card[0]] -= 1
        remaining_structure = structure_score_from_counts(
            color_counts,
            value_counts,
            remaining_len,
        )

        score = 1.0 + 0.45 * combo_len + 1.2 * remaining_structure
        score += 0.45 * (remaining_structure - current_structure)
        if remaining_len == 0:
            score += 4.0
        elif is_uniform_from_counts(color_counts, value_counts, remaining_len):
            score += 2.25

        if state.table:
            overpay = max(0.0, math.log1p(value) - math.log1p(state.table_value))
            score += 0.6 / (1.0 + overpay)
            score -= 0.08 * overpay
        else:
            low_play = sum(NUM_VALUES + 1 - card[0] for card in combo)
            score += 0.35 * low_play / (NUM_VALUES * combo_len)
        scores[action] = max(score, 0.05)

    return scores


def pruned_search_actions(
    state: OdinState,
    player_id: int,
    legal: list[Move],
    *,
    max_actions: int = 12,
) -> list[Move]:
    """Return a high-quality legal subset for Odin search profiles.

    This is intentionally a public-information heuristic: it scores only the
    acting player's hand and public table state. If the legal set is already
    small, preserve it exactly.
    """
    if max_actions < 1:
        raise ValueError("max_actions must be >= 1")
    if len(legal) <= max_actions:
        return list(legal)

    scores = policy_prior_scores(state, player_id, legal)
    ranked = sorted(
        enumerate(legal),
        key=lambda item: (scores.get(item[1], 0.0), -item[0]),
        reverse=True,
    )
    return [action for _, action in ranked[:max_actions]]
