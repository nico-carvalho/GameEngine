"""Chance-outcome helpers shared by MCTS tree expansion and sampling.

Extracted from ``algorithms/mcts/search.py`` (docs/archive/REFACTOR.md M-C). Keeping
chance-related helpers in one module clarifies the subtle distinction
between tree expansion (bucketed outcomes) and exact chance sampling
(``Game.sample_chance_action`` in rollouts and environments).
"""

from __future__ import annotations

import random
from typing import Any

from algorithms.mcts.node import MCTSNode
from engine.game import Game


def tree_chance_outcomes(game: Game, state: Any) -> list[tuple[Any, float]]:
    """Outcome list to use when *expanding* a chance node in the tree.

    Calls ``chance_outcomes_bucketed`` directly: it's a first-class hook
    on the ``Game`` ABC that defaults to ``chance_outcomes`` when a
    game doesn't benefit from bucketing. Fewer tree children means
    visit counts concentrate faster per bucket and UCB converges
    quicker; the one-time cost of building the bucket dict is amortized
    over many tree visits.
    """
    return game.chance_outcomes_bucketed(state)


def sample_chance_action(rng: random.Random, outcomes: list[tuple[Any, float]]) -> Any:
    """Sample one action from ``outcomes`` by probability.

    Inverse-CDF sampling: `O(len(outcomes))` but hits hot-path speed
    because rollouts keep the distribution tiny (single draw per call).
    """
    outcomes = [(action, prob) for action, prob in outcomes if prob > 0]
    if not outcomes:
        raise ValueError("Chance node has no positive-probability outcome")
    r = rng.random() * sum(prob for _, prob in outcomes)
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
    for child, w in zip(node.children, weights, strict=False):
        cum += w
        if r < cum:
            return child
    return node.children[-1]
