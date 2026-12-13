from __future__ import annotations

from typing import Any, cast

from engine.game import Game
from games.four_in_a_row.game import FourInARowGame
from strategy.adapters.base import StrategyGameAdapter


def response_label(first: int, reply: int, cols: int = 7) -> str:
    a, b = min((first, reply), (cols - 1 - first, cols - 1 - reply))
    return f"response:column:{a}>column:{b}"


class FourInARowStrategyAdapter(StrategyGameAdapter):
    game_key = "four_in_a_row"

    def state_features(self, game: Game, state: Any, actor: int) -> dict[str, Any]:
        center = state.cols // 2
        return {
            "ply": state._move_count,
            "seat": actor,
            "to_move": state.current,
            "center_own": sum(row[center] == actor + 1 for row in state.grid),
            "center_opponent": sum(row[center] == (1 - actor) + 1 for row in state.grid),
            "own_immediate_wins": len(
                cast(FourInARowGame, game)._winning_columns_for_player(state, actor)
            ),
            "opponent_immediate_wins": len(
                cast(FourInARowGame, game)._winning_columns_for_player(state, 1 - actor)
            ),
        }

    def action_features(self, game: Game, state: Any, actor: int, action: int) -> dict[str, Any]:
        center = (state.cols - 1) / 2.0
        own_wins = cast(FourInARowGame, game)._winning_columns_for_player(state, actor)
        opponent_wins = cast(FourInARowGame, game)._winning_columns_for_player(state, 1 - actor)
        canonical = min(action, state.cols - 1 - action)
        if action in own_wins:
            family = "winning_attack"
        elif action in opponent_wins:
            family = "defense"
        elif action == int(center):
            family = "center_development"
        elif action in (0, state.cols - 1):
            family = "edge_development"
        else:
            family = "attack_development"
        post = game.clone_state(state)
        game.apply_action(post, action)
        threats_created = len(cast(FourInARowGame, game)._winning_columns_for_player(post, actor))
        opponent_threats_after = len(
            cast(FourInARowGame, game)._winning_columns_for_player(post, 1 - actor)
        )
        return {
            "family": family,
            "column": action,
            "canonical_column": canonical,
            "center_distance": abs(action - center),
            "map_bin": f"column:{canonical}",
            "blocks_immediate_loss": action in opponent_wins,
            "wins_immediately": action in own_wins,
            "threats_created": threats_created,
            "creates_fork": threats_created >= 2,
            "opponent_threats_after": opponent_threats_after,
        }
