"""Tree node for MCTS with UCT.

Extracted from ``algorithms/mcts/search.py`` (REFACTOR.md M-C) so that
the tree data structure, the chance-outcome helpers, the rollout logic
and the search orchestration each live in a single-responsibility
module. ``MCTSNode`` is re-exported from ``algorithms.mcts.search`` for
backwards compatibility — downstream code importing ``MCTSNode`` from
either location keeps working.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


class MCTSNode:
    """A node in the MCTS search tree.

    ``chance_probs`` maps each outcome action to its probability when
    this node is a chance node, and is an empty dict for decision / leaf
    nodes. Keeping it as a plain ``Dict[Any, float]`` (rather than
    ``Optional[Dict[...]]``, see REFACTOR.md N5) removes a redundant
    discriminator — ``is_chance`` already tells us whether the dict is
    populated — and simplifies the weighted-sampling helper
    :func:`algorithms.mcts.chance.sample_chance_child` which no longer
    has to do a ``None`` check.

    Used by the selection phase to sample children proportional to their
    probability, which is required for correctness once games expose
    non-uniform bucketed outcomes via ``chance_outcomes_bucketed``: a
    plain ``rng.choice`` would weight a 1-in-48 bucket the same as a
    4-in-48 bucket.
    """

    __slots__ = (
        "parent", "action", "children", "visit_count",
        "total_rewards", "untried_actions", "player_id",
        "is_chance", "chance_probs",
    )

    def __init__(
        self,
        parent: Optional["MCTSNode"],
        action: Any,
        player_id: int,
        untried_actions: List[Any],
        is_chance: bool = False,
        chance_probs: Optional[Dict[Any, float]] = None,
    ) -> None:
        self.parent = parent
        self.action = action
        self.player_id = player_id
        self.children: List[MCTSNode] = []
        self.visit_count = 0
        self.total_rewards: Dict[int, float] = {}
        self.untried_actions = list(untried_actions)
        self.is_chance = is_chance
        self.chance_probs: Dict[Any, float] = chance_probs or {}

    @property
    def is_fully_expanded(self) -> bool:
        return len(self.untried_actions) == 0

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def average_reward(self, player_id: int) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.total_rewards.get(player_id, 0.0) / self.visit_count

    def ucb1(self, player_id: int, exploration: float) -> float:
        """UCB1 score for this node from ``player_id``'s perspective.

        Only well-defined for non-root nodes: the root has no parent
        visit count. Callers (``_best_ucb_child``) never invoke this on
        the root because selection only descends from an already-visited
        parent. The assertion below is a contract check (C3 in
        REFACTOR.md) that makes the invariant explicit.
        """
        assert self.parent is not None, "ucb1 called on root MCTSNode (no parent visit count)"
        if self.visit_count == 0:
            return float("inf")
        exploit = self.average_reward(player_id)
        explore = exploration * math.sqrt(
            math.log(self.parent.visit_count) / self.visit_count
        )
        return exploit + explore
