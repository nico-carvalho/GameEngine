"""Action-selection helpers for tabular RL."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence


def greedy_action(q_values: Mapping[int, float], legal_actions: Sequence[int]) -> int:
    if not legal_actions:
        raise ValueError("Cannot select an action with no legal actions")
    return max(legal_actions, key=lambda action: (q_values.get(action, 0.0), -action))


def epsilon_greedy_action(
    q_values: Mapping[int, float],
    legal_actions: Sequence[int],
    *,
    epsilon: float,
    rng: random.Random,
) -> int:
    if not legal_actions:
        raise ValueError("Cannot select an action with no legal actions")
    if rng.random() < max(0.0, min(1.0, epsilon)):
        return rng.choice(list(legal_actions))
    return greedy_action(q_values, legal_actions)


def expected_epsilon_greedy_value(
    q_values: Mapping[int, float],
    legal_actions: Sequence[int],
    *,
    epsilon: float,
) -> float:
    if not legal_actions:
        return 0.0
    eps = max(0.0, min(1.0, epsilon))
    n = len(legal_actions)
    values = {action: q_values.get(action, 0.0) for action in legal_actions}
    best = max(values.values())
    greedy = [action for action, value in values.items() if value == best]
    greedy_bonus = (1.0 - eps) / len(greedy)
    expected = 0.0
    for action, value in values.items():
        prob = eps / n
        if action in greedy:
            prob += greedy_bonus
        expected += prob * value
    return expected
