"""Shared action-selection helper for agents and search."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from engine.game import Game


class ActionPolicyMode:
    """Action-selection modes for agents/search profiles."""

    RULES = "rules"
    FILTERED = "filtered"
    GUARDED = "guarded"
    PRUNED = "pruned"


@dataclass(frozen=True)
class ActionSelection:
    """Result of applying an action policy to one state."""

    full_actions: list[Any]
    actions: list[Any]
    forced_action: Any | None = None
    mode: str = ActionPolicyMode.RULES
    filter_applied: bool = False
    filter_fallback: bool = False

    @property
    def forced(self) -> bool:
        return self.forced_action is not None

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "action_policy_mode": self.mode,
            "root_legal_count": len(self.full_actions),
            "root_filtered_count": len(self.actions),
            "root_filter_applied": self.filter_applied,
            "root_filter_fallback": self.filter_fallback,
        }


def select_actions(
    game: Game,
    state: Any,
    *,
    player_id: int | None = None,
    legal_actions: Sequence[Any] | None = None,
    mode: str = ActionPolicyMode.RULES,
) -> ActionSelection:
    """Return the action set an agent/search profile should consider."""

    if mode not in {
        ActionPolicyMode.RULES,
        ActionPolicyMode.FILTERED,
        ActionPolicyMode.GUARDED,
        ActionPolicyMode.PRUNED,
    }:
        raise ValueError(f"Unknown action policy mode: {mode!r}")

    full_actions = list(game.legal_actions(state) if legal_actions is None else legal_actions)
    forced_action = None
    if full_actions and mode == ActionPolicyMode.GUARDED:
        pid = game.current_player(state) if player_id is None else player_id
        forced_action = game.forced_action(state, pid, full_actions)
        if forced_action is not None and forced_action not in full_actions:
            raise ValueError(f"{type(game).__name__}.forced_action returned illegal action")
    actions = list(full_actions)
    filter_applied = False
    filter_fallback = False
    if full_actions and mode == ActionPolicyMode.PRUNED:
        pid = game.current_player(state) if player_id is None else player_id
        pruned = list(game.search_actions(state, pid, full_actions))
        illegal = [action for action in pruned if action not in full_actions]
        if illegal:
            raise ValueError(f"{type(game).__name__}.search_actions returned illegal action")
        deduped: list[Any] = []
        for action in pruned:
            if action not in deduped:
                deduped.append(action)
        if deduped:
            actions = deduped
            filter_applied = len(actions) != len(full_actions)
        else:
            filter_fallback = True

    return ActionSelection(
        full_actions=full_actions,
        actions=actions,
        forced_action=forced_action,
        mode=mode,
        filter_applied=filter_applied,
        filter_fallback=filter_fallback,
    )


__all__ = ["ActionPolicyMode", "ActionSelection", "select_actions"]
