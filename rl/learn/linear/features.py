"""Feature extraction for linear 4IR value approximation."""

from __future__ import annotations

from games.four_in_a_row.game import FourInARowGame
from games.four_in_a_row.state import FourInARowState
from rl.learn.common.encoding import FEATURE_NAMES as FEATURE_NAMES
from rl.learn.common.encoding import action_features


def features_for_action(
    game: FourInARowGame,
    state: FourInARowState,
    action: int,
    *,
    player_id: int | None = None,
) -> list[float]:
    return action_features(game, state, action, player_id=player_id)
