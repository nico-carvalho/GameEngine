"""Stable baseline agent factories for 4IR learning experiments."""

from __future__ import annotations

from agents.base import Agent
from agents.defaults import VALID_AGENT_KEYS, AgentRequest, make_tuned_heuristic
from engine.game import Game
from games.four_in_a_row.game import FourInARowGame

# Keep the historical tuned label for course reports.
BASELINE_KEYS: tuple[str, ...] = (*VALID_AGENT_KEYS, "heuristic_tuned")


def make_baseline_agent(
    key: str,
    *,
    game: Game | None = None,
    seed: int | None = None,
    config_dir: str = "configs",
) -> Agent:
    normalized = key.lower()
    if normalized == "heuristic_tuned":
        return make_tuned_heuristic(
            game or FourInARowGame(),
            label="heuristic_tuned",
            config_dir=config_dir,
        )
    if normalized in VALID_AGENT_KEYS:
        return AgentRequest(normalized, "arena", label=normalized)(
            seed, game=game or FourInARowGame()
        )
    raise KeyError(f"Unknown 4IR baseline key: {key!r}")
