"""Stable baseline agent factories for 4IR learning experiments."""

from __future__ import annotations

from agents.base import Agent
from agents.defaults import make_tuned_heuristic
from agents.heuristic_agent import HeuristicAgent
from agents.mcts_agent import MCTSAgent
from agents.random_agent import RandomAgent
from agents.tree_search_agent import AlphaBetaAgent
from engine.game import Game
from games.four_in_a_row.game import FourInARowGame

BASELINE_KEYS: tuple[str, ...] = (
    "random",
    "heuristic",
    "heuristic_tuned",
    "mcts_trunc_8_fast",
    "alphabeta",
)


def make_baseline_agent(
    key: str,
    *,
    game: Game | None = None,
    seed: int | None = None,
    config_dir: str = "configs",
) -> Agent:
    normalized = key.lower()
    if normalized == "random":
        return RandomAgent(seed=seed, label="random")
    if normalized == "heuristic":
        return HeuristicAgent(label="heuristic")
    if normalized == "heuristic_tuned":
        return make_tuned_heuristic(
            game or FourInARowGame(),
            label="heuristic_tuned",
            config_dir=config_dir,
        )
    if normalized == "mcts_trunc_8_fast":
        return MCTSAgent(
            iterations=64,
            rollout_truncation_depth=8,
            seed=seed,
            label="mcts_trunc_8_fast",
        )
    if normalized == "alphabeta":
        return AlphaBetaAgent(
            depth=4,
            use_transposition_table=True,
            label="alphabeta",
        )
    raise KeyError(f"Unknown 4IR baseline key: {key!r}")
