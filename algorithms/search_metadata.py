"""Shared helpers for search diagnostic metadata."""

from __future__ import annotations

from typing import Any


def search_metadata(
    *,
    algo: str,
    selector_mode: str | None = None,
    forced_action: bool | None = None,
    single_legal_action: bool | None = None,
    tree_reuse: bool | None = None,
    tree_reuse_enabled: bool | None = None,
    chance_outcome_mode: str | None = None,
    rollout_truncation_depth: int | None = None,
    effective_rollout_truncation_depth: int | None = None,
    leaf_value_source: str | None = None,
    node_count: int | None = None,
    depth: int | None = None,
    max_depth: int | None = None,
    completed_depth: int | None = None,
    timed_out: bool | None = None,
    value_domain: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Return canonical search metadata while preserving caller extras."""

    if value_domain is None:
        if algo.startswith("mcts") or algo == "is_puct":
            value_domain = "reward"
        elif algo in {"minimax", "alphabeta", "alphabeta_iterative", "single_player"}:
            value_domain = "utility"
    payload: dict[str, Any] = {"algo": algo, "search_semantics_version": 2}
    canonical = {
        "selector_mode": selector_mode,
        "forced_action": forced_action,
        "single_legal_action": single_legal_action,
        "tree_reuse": tree_reuse,
        "tree_reuse_enabled": tree_reuse_enabled,
        "chance_outcome_mode": chance_outcome_mode,
        "rollout_truncation_depth": rollout_truncation_depth,
        "effective_rollout_truncation_depth": effective_rollout_truncation_depth,
        "leaf_value_source": leaf_value_source,
        "node_count": node_count,
        "depth": depth,
        "max_depth": max_depth,
        "completed_depth": completed_depth,
        "timed_out": timed_out,
        "value_domain": value_domain,
    }
    payload.update({key: value for key, value in canonical.items() if value is not None})
    payload.update(extra)
    return payload
