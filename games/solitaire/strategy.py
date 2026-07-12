"""Heuristic-agent strategy policy kept separate from Klondike rules."""

from __future__ import annotations

from dataclasses import dataclass

DIRECT_FOUNDATION_ACTIONS = frozenset({"WASTE_TO_FOUNDATION", "TABLEAU_TO_FOUNDATION"})
STOCK_FLOW_ACTIONS = frozenset({"DRAW_STOCK", "RESET_STOCK"})
SETUP_ACTIONS = frozenset({"TABLEAU_TO_TABLEAU", "FOUNDATION_TO_TABLEAU"})
ACTION_SCORE_BOUNDS = (-1.0, 1.0)


@dataclass(frozen=True)
class ActionStrategyWeights:
    foundation_progress: float = 0.18
    waste_to_tableau: float = 0.08
    reveal_hidden: float = 0.16
    unlock_progress: float = 0.10
    foundation_rollback: float = 0.22
    productive_foundation_rollback: float = 0.08
    unproductive_tableau_move: float = 0.18
    extra_moved_card: float = 0.015
    creates_empty_column: float = 0.04
    stock_flow: float = 0.01
    repeated_stock_flow: float = 0.30
    repeated_other: float = 0.20


DEFAULT_ACTION_STRATEGY = ActionStrategyWeights()


def adjusted_action_score(
    value_after_action: float,
    *,
    action_kind: str,
    moved_count: int,
    direct: bool,
    reveals_hidden: bool,
    creates_empty: bool,
    repeated: bool,
    unlocked_progress: bool,
    weights: ActionStrategyWeights = DEFAULT_ACTION_STRATEGY,
) -> float:
    """Apply named action guidance without depending on mutable game state."""
    score = value_after_action
    if action_kind in DIRECT_FOUNDATION_ACTIONS:
        score += weights.foundation_progress
    elif action_kind == "WASTE_TO_TABLEAU":
        score += weights.waste_to_tableau
    elif reveals_hidden:
        score += weights.reveal_hidden
    elif unlocked_progress:
        score += weights.unlock_progress

    if action_kind == "FOUNDATION_TO_TABLEAU":
        score -= (
            weights.productive_foundation_rollback
            if unlocked_progress
            else weights.foundation_rollback
        )
    elif action_kind == "TABLEAU_TO_TABLEAU" and not direct and not unlocked_progress:
        score -= weights.unproductive_tableau_move
        score -= weights.extra_moved_card * max(0, moved_count - 1)
        if creates_empty:
            score += weights.creates_empty_column
    elif action_kind in STOCK_FLOW_ACTIONS:
        score += weights.stock_flow

    if repeated:
        score -= (
            weights.repeated_stock_flow
            if action_kind in STOCK_FLOW_ACTIONS
            else weights.repeated_other
        )

    low, high = ACTION_SCORE_BOUNDS
    return max(low, min(high, score))


__all__ = [
    "ACTION_SCORE_BOUNDS",
    "DEFAULT_ACTION_STRATEGY",
    "DIRECT_FOUNDATION_ACTIONS",
    "SETUP_ACTIONS",
    "STOCK_FLOW_ACTIONS",
    "ActionStrategyWeights",
    "adjusted_action_score",
]
