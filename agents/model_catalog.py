"""Canonical metadata for the deliberately small public model surface."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelDescriptor:
    key: str
    display_name: str
    family: str
    framework_agent: bool = True
    optimized: bool = False

    experimental: bool = False
    diagnostic: bool = False
    deprecated: bool = False
    supported_games: tuple[str, ...] | None = None
    promotion_eligible: bool = True


_DESCRIPTORS = (
    ModelDescriptor("human", "Human", "human", framework_agent=False),
    ModelDescriptor("random", "Random", "policy"),
    ModelDescriptor("heuristic", "Heuristic", "policy"),
    ModelDescriptor("mcts", "MCTS", "mcts"),
    ModelDescriptor(
        "mcts_trunc_8_fast",
        "Optimised MCTS (MCTS-Trunc-8)",
        "mcts",
        optimized=True,
    ),
    ModelDescriptor("alphabeta", "AlphaBeta", "alphabeta"),
    ModelDescriptor("belief_alphabeta", "Belief AlphaBeta", "alphabeta"),
    ModelDescriptor("is_puct", "IS-PUCT", "is_puct"),
    ModelDescriptor(
        "is_puct_fast",
        "Optimised IS-PUCT (IS-PUCT-Fast)",
        "is_puct",
        optimized=True,
    ),
)

MODEL_CATALOG = {descriptor.key: descriptor for descriptor in _DESCRIPTORS}


def get_model_descriptor(key: str) -> ModelDescriptor:
    try:
        return MODEL_CATALOG[key]
    except KeyError as exc:
        raise KeyError(f"Unknown model key: {key}") from exc


def model_keys(*, category: str | None = None, include_deprecated: bool = True) -> tuple[str, ...]:
    descriptors: tuple[ModelDescriptor, ...] = _DESCRIPTORS
    if not include_deprecated:
        descriptors = tuple(item for item in descriptors if not item.deprecated)
    if category == "framework":
        descriptors = tuple(item for item in descriptors if item.framework_agent)
    elif category in {"core_search", "profile"}:
        descriptors = tuple(item for item in descriptors if item.key != "human")
    elif category in {"experimental", "diagnostic", "deprecated"}:
        descriptors = tuple(item for item in descriptors if getattr(item, category))
    elif category == "rules":
        # Compatibility category: no rule-only agents are in the public catalog.
        return ()
    return tuple(item.key for item in descriptors)


__all__ = ["MODEL_CATALOG", "ModelDescriptor", "get_model_descriptor", "model_keys"]
