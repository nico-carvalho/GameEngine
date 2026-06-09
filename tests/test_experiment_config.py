"""Tests for :class:`experiments.config.ExperimentConfig` (REFACTOR.md §7)."""

from __future__ import annotations

from agents.defaults import INTERACTIVE, TOURNAMENT
from experiments.config import ExperimentConfig


def test_defaults_are_deterministic_and_serialisable() -> None:
    cfg = ExperimentConfig(
        game_key="schotten_totten",
        agent_names=["mcts", "random"],
    )
    d = cfg.to_dict()
    assert d["game_key"] == "schotten_totten"
    assert d["agent_names"] == ["mcts", "random"]
    assert d["profile"] == TOURNAMENT.name
    assert d["parallel"] is False
    assert d["strict_reproducible"] is False


def test_agent_names_are_coerced_to_tuple_for_immutability() -> None:
    names = ["a", "b", "c"]
    cfg = ExperimentConfig(game_key="schotten_totten", agent_names=names)
    assert cfg.agent_names == ("a", "b", "c")
    # Mutating the original list does not leak in.
    names.append("d")
    assert cfg.agent_names == ("a", "b", "c")


def test_with_overrides_returns_new_instance() -> None:
    cfg = ExperimentConfig(
        game_key="odin",
        agent_names=["mcts", "heuristic"],
        seed=1,
    )
    new = cfg.with_overrides(seed=99, games_per_matchup=5, profile=INTERACTIVE)
    assert new is not cfg
    assert new.seed == 99
    assert new.games_per_matchup == 5
    assert new.profile is INTERACTIVE
    # Original is untouched (frozen dataclass).
    assert cfg.seed == 1
    assert cfg.profile is TOURNAMENT
