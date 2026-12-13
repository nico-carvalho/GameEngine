"""Canonical global-atlas presets and model safety constraints."""

from __future__ import annotations

from dataclasses import replace

from strategy.types import StrategyExperimentSpec

GLOBAL_PRESETS: dict[str, StrategyExperimentSpec] = {
    "four_in_a_row": StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("alphabeta", "mcts_trunc_8_fast", "heuristic", "random"),
    ),
    "schotten_totten": StrategyExperimentSpec(
        "schotten_totten",
        (2,),
        ("is_puct", "belief_alphabeta", "heuristic", "random"),
        determinization_worlds=20,
    ),
    "kingdomino": StrategyExperimentSpec(
        "kingdomino",
        (2, 3, 4),
        ("mcts", "alphabeta", "heuristic", "random"),
    ),
    "odin": StrategyExperimentSpec(
        "odin",
        (2, 3, 4, 5, 6),
        ("is_puct", "belief_alphabeta", "heuristic", "random"),
        determinization_worlds=20,
    ),
    "checkers": StrategyExperimentSpec(
        "checkers",
        (2,),
        ("alphabeta", "mcts_trunc_8_fast", "heuristic", "random"),
    ),
}

# The first practical campaign is deliberately a heuristic-only pilot.  These
# are games per lineup; paired forced openings add matches, but the complete
# five-game plan stays below a few thousand matches instead of expanding to
# more than a million model games.
ATLAS_BUDGETS = {
    "four_in_a_row": 50,
    "checkers": 100,
    "schotten_totten": 50,
    "kingdomino": 30,
    "odin": 20,
}

ATLAS_INTERVENTION_BLOCKS = {
    "four_in_a_row": 25,
    "checkers": 50,
    "schotten_totten": 25,
    "kingdomino": 15,
    "odin": 10,
}


def strategy_preset(game_key: str, *, games: int | None = None) -> StrategyExperimentSpec:
    try:
        spec = GLOBAL_PRESETS[game_key]
    except KeyError as exc:
        raise ValueError(f"no global strategy preset for {game_key!r}") from exc
    return replace(
        spec,
        games_per_configuration=(spec.games_per_configuration if games is None else games),
    )


def atlas_preset(game_key: str) -> StrategyExperimentSpec:
    target_budget = ATLAS_BUDGETS[game_key]
    intervention_blocks = ATLAS_INTERVENTION_BLOCKS[game_key]
    base = strategy_preset(game_key)
    return replace(
        base,
        model_keys=("mcts_trunc_8_fast",) if game_key == "four_in_a_row" else ("heuristic",),
        games_per_configuration=target_budget,
        comparison_profiles=(),
        metadata={
            "sampling_plan": (
                "stochastic_mcts_pilot_atlas"
                if game_key == "four_in_a_row"
                else "heuristic_pilot_atlas"
            ),
            "target_paired_blocks": intervention_blocks,
            "unique_seed_blocks_per_configuration": target_budget,
            "intervention_blocks": intervention_blocks,
            "max_intervention_arms": 12,
            "paired_seeds": True,
            "scope": "exploratory_global_strategy",
        },
    )


__all__ = [
    "ATLAS_BUDGETS",
    "ATLAS_INTERVENTION_BLOCKS",
    "GLOBAL_PRESETS",
    "atlas_preset",
    "strategy_preset",
]
