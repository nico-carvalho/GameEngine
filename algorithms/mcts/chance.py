"""Chance-outcome helpers shared by MCTS tree expansion and sampling.

Extracted from ``algorithms/mcts/search.py`` (REFACTOR.md M-C). Keeping
chance-related helpers in one module clarifies the subtle distinction
between tree expansion (bucketed outcomes) and exact chance sampling
(``Game.sample_chance_action`` in rollouts and environments).
"""

from __future__ import annotations

import random
from typing import Any, List, Tuple

from algorithms.mcts.node import MCTSNode
from engine.game import Game


def tree_chance_outcomes(game: Game, state: Any) -> List[Tuple[Any, float]]:
    """Outcome list to use when *expanding* a chance node in the tree.

    Calls ``chance_outcomes_bucketed`` directly: it's a first-class hook
    on the ``Game`` ABC that defaults to ``chance_outcomes`` when a
    game doesn't benefit from bucketing. Fewer tree children means
    visit counts concentrate faster per bucket and UCB converges
    quicker; the one-time cost of building the bucket dict is amortized
    over many tree visits.
    """
    return game.chance_outcomes_bucketed(state)


def rollout_chance_outcomes(game: Game, state: Any) -> List[Tuple[Any, float]]:
    """Outcome list to use when *sampling* a chance node during rollout.

    Stays on the exact ``chance_outcomes`` list: rollout draws a single
    sample per call, so re-bucketing every time would be pure overhead
    (the bucket dict is rebuilt per call because the state mutates each
    rollout step). Uniform-prob sampling over the raw list is O(1) via
    ``random.choice`` — cheaper than ``random.choices(..., weights=...)``
    on the bucketed distribution.
    """
    return game.chance_outcomes(state)


def sample_chance_action(rng: random.Random, outcomes: List[Tuple[Any, float]]) -> Any:
    """Sample one action from ``outcomes`` by probability.

    Inverse-CDF sampling: `O(len(outcomes))` but hits hot-path speed
    because rollouts keep the distribution tiny (single draw per call).
    """
    r = rng.random()
    cumulative = 0.0
    for action, prob in outcomes:
        cumulative += prob
        if r < cumulative:
            return action
    return outcomes[-1][0]


def sample_chance_child(rng: random.Random, node: MCTSNode) -> MCTSNode:
    """Pick a child of ``node`` proportional to its declared probability.

    ``node.chance_probs`` is always a ``dict`` (empty for non-chance
    nodes, populated for chance nodes). Empty / all-zero weights fall
    back to a uniform ``rng.choice`` — this keeps the helper safe even
    if a future bucketing override returns a degenerate distribution.
    """
    probs_map = node.chance_probs
    if not probs_map:
        return rng.choice(node.children)
    weights = [probs_map.get(child.action, 0.0) for child in node.children]
    total = sum(weights)
    if total <= 0.0:
        return rng.choice(node.children)
    r = rng.random() * total
    cum = 0.0
    for child, w in zip(node.children, weights):
        cum += w
        if r < cum:
            return child
    return node.children[-1]
