"""Lightweight rollout policy for Odin.

OdinGame keeps single-card decisions cheap and includes complete combination
responses on multi-card tables. The policy uses public hand/table information.
"""

from __future__ import annotations

import random
from typing import Any

from engine.game import Game
from games.odin.cards import NUM_VALUES
from games.odin.policy import (
    group_counts,
    is_uniform_from_counts,
    policy_prior_scores,
    structure_score,
    structure_score_from_counts,
)
from games.odin.state import Move, OdinState, Phase


def _play_score(
    state: OdinState,
    action: Move,
    color_counts: list[int] | None = None,
    value_counts: list[int] | None = None,
    current_structure: float | None = None,
) -> float:
    card = action[1][0]
    hand = state.hands[state.current_player]
    if color_counts is None or value_counts is None:
        color_counts, value_counts = group_counts(hand)

    remaining_len = len(hand) - 1
    if remaining_len == 0:
        return 10.0

    if current_structure is None:
        current_structure = structure_score_from_counts(color_counts, value_counts, len(hand))
    remaining_color_counts = color_counts.copy()
    remaining_value_counts = value_counts.copy()
    remaining_color_counts[card[1]] -= 1
    remaining_value_counts[card[0]] -= 1
    remaining_structure = structure_score_from_counts(
        remaining_color_counts,
        remaining_value_counts,
        remaining_len,
    )
    score = 1.0
    score += 1.25 * (NUM_VALUES + 1 - card[0]) / NUM_VALUES
    score += 0.75 * remaining_structure
    score += 0.65 * (remaining_structure - current_structure)

    group_damage = max(color_counts[card[1]], value_counts[card[0]])
    remaining_color = color_counts[card[1]] - 1
    remaining_value = value_counts[card[0]] - 1
    if group_damage >= max(3, len(hand) // 2) and max(remaining_color, remaining_value) < 2:
        score -= 0.75
    elif remaining_structure >= current_structure:
        score += 0.35
    if is_uniform_from_counts(remaining_color_counts, remaining_value_counts, remaining_len):
        score += 2.5
    if len(hand) <= 2:
        score += 0.75
    if state.table:
        overpay = max(0, card[0] - state.table_value)
        score += 0.25 / max(1, overpay)
        score -= 0.12 * overpay
    return float(score)


def _keep_score(state: OdinState, action: Move) -> float:
    card = action[1]
    hand = state.hands[state.current_player]
    without_pending = [held for held in hand if held not in state.pending_old_cards]
    return structure_score(without_pending + [card])


def heuristic_rollout_policy(
    game: Game,
    state: OdinState,
    rng: random.Random,
) -> Any:
    actions = game.legal_actions_rollout(state)
    if not actions:
        return None

    if state.phase == Phase.PLAY_OR_PASS and len(state.table) > 1:
        scores = policy_prior_scores(state, state.current_player, actions)
        ranked = sorted(
            enumerate(actions),
            key=lambda item: (scores[item[1]], -item[0]),
            reverse=True,
        )
        if len(ranked) > 1 and rng.random() < 0.10:
            return rng.choice(ranked[:3])[1]
        return ranked[0][1]

    scored: list[tuple[float, Move]] = []
    best_play_score: float | None = None
    hand = state.hands[state.current_player]
    color_counts, value_counts = group_counts(hand)
    current_structure = structure_score_from_counts(color_counts, value_counts, len(hand))
    for action in actions:
        kind = action[0]
        if kind == "KEEP":
            score = _keep_score(state, action)
        elif kind == "PLAY":
            score = _play_score(
                state,
                action,
                color_counts,
                value_counts,
                current_structure,
            )
            if best_play_score is None or score > best_play_score:
                best_play_score = score
        else:
            pass_bonus = 0.15 if state.table else -0.75
            score = pass_bonus + 0.6 * current_structure
            if best_play_score is not None and best_play_score >= 2.0:
                score -= 0.65
        scored.append((score + rng.random() * 1e-6, action))

    if len(scored) > 1 and rng.random() < 0.10:
        top_count = min(3, len(scored))
        top = sorted(scored, key=lambda item: item[0], reverse=True)[:top_count]
        return rng.choice(top)[1]
    return max(scored, key=lambda item: item[0])[1]
