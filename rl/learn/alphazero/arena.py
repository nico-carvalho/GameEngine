"""Arena promotion gates for learning experiments."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rl.learn.common.metrics import AgentFactory, GameFactory, HeadToHeadResult, evaluate_head_to_head


@dataclass(frozen=True)
class ArenaConfig:
    games: int = 20
    promotion_win_rate: float = 0.55
    max_turns: int = 10_000
    seed: int | None = None


@dataclass(frozen=True)
class ArenaResult:
    result: HeadToHeadResult
    promoted: bool
    metadata: dict[str, Any] = field(default_factory=dict)


def run_arena(
    game_factory: GameFactory,
    candidate_factory: AgentFactory,
    incumbent_factory: AgentFactory,
    *,
    config: ArenaConfig | None = None,
) -> ArenaResult:
    cfg = config or ArenaConfig()
    result = evaluate_head_to_head(
        game_factory,
        candidate_factory,
        incumbent_factory,
        games=cfg.games,
        max_turns=cfg.max_turns,
        seed=cfg.seed,
    )
    return ArenaResult(
        result=result,
        promoted=(
            result.clean_games == result.games
            and result.win_rate >= cfg.promotion_win_rate
        ),
        metadata={
            "promotion_win_rate": cfg.promotion_win_rate,
            "requires_clean_games": True,
            "promotion_eligible": False,
            "scope": "learning_ladder",
        },
    )
