"""Production learning entry points. The course registry is independent."""

from __future__ import annotations

from engine.game import Game
from games.registry import find_game_spec
from rl.contracts import Capability, LearningSpec
from rl.games.four_in_a_row.adapter import SPEC as FOUR_IN_A_ROW
from rl.games.schotten_totten.adapter import SPEC as SCHOTTEN_TOTTEN

LEARNERS: dict[str, LearningSpec] = {
    spec.key: spec
    for spec in (
        FOUR_IN_A_ROW,
        SCHOTTEN_TOTTEN,
        LearningSpec("checkers"),
        LearningSpec("kingdomino"),
        LearningSpec("odin"),
        LearningSpec("solitaire"),
        LearningSpec("solitaire_legacy"),
    )
}


def learning_games(capability: Capability) -> tuple[str, ...]:
    return tuple(key for key, spec in LEARNERS.items() if getattr(spec, capability))


def get_learner(key: str) -> LearningSpec:
    try:
        return LEARNERS[key]
    except KeyError as error:
        raise ValueError(f"No learning adapter registered for {key}") from error


def collection_adapter(game: Game) -> LearningSpec | None:
    """Allow standalone engine fixtures to use generic search targets."""
    spec = find_game_spec(game)
    return None if spec is None else get_learner(spec.key)
