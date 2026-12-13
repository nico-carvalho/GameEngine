from __future__ import annotations

from typing import Any

from engine.game import Game
from games.checkers.state import P0_KING, P0_MAN, P1_KING, P1_MAN
from strategy.adapters.base import StrategyGameAdapter


class CheckersStrategyAdapter(StrategyGameAdapter):
    game_key = "checkers"

    def state_features(self, game: Game, state: Any, actor: int) -> dict[str, Any]:
        own = (P0_MAN, P0_KING) if actor == 0 else (P1_MAN, P1_KING)
        opp = (P1_MAN, P1_KING) if actor == 0 else (P0_MAN, P0_KING)
        own_pieces = [
            (r, c, p) for r, row in enumerate(state.board) for c, p in enumerate(row) if p in own
        ]
        opp_pieces = [
            (r, c, p) for r, row in enumerate(state.board) for c, p in enumerate(row) if p in opp
        ]
        return {
            "ply": state.ply_count,
            "seat": actor,
            "own_men": sum(p in (P0_MAN, P1_MAN) for _, _, p in own_pieces),
            "own_kings": sum(p in (P0_KING, P1_KING) for _, _, p in own_pieces),
            "opponent_men": sum(p in (P0_MAN, P1_MAN) for _, _, p in opp_pieces),
            "opponent_kings": sum(p in (P0_KING, P1_KING) for _, _, p in opp_pieces),
            "own_center": sum(2 <= r <= 7 and 2 <= c <= 7 for r, c, _ in own_pieces),
            "opponent_center": sum(2 <= r <= 7 and 2 <= c <= 7 for r, c, _ in opp_pieces),
            "mobility": len(game.legal_actions(state)),
        }

    def action_features(self, game: Game, state: Any, actor: int, action: Any) -> dict[str, Any]:
        sr, sc = action.path[0]
        er, ec = action.path[-1]
        perspective_row = er
        canonical_col = ec
        piece = state.board[sr][sc]
        promotes = (piece == P0_MAN and er == 0) or (piece == P1_MAN and er == 9)
        promotion_row = 0 if actor == 0 else 9
        distance_before = abs(sr - promotion_row)
        distance_after = abs(er - promotion_row)
        back_rank = 9 if actor == 0 else 0
        post = game.clone_state(state)
        game.apply_action(post, action)
        post_mobility = len(game.legal_actions(post)) if not game.is_terminal(post) else 0
        if action.captures:
            family = "forced_capture"
        elif promotes:
            family = "promotion_attack"
        elif ec in (0, 9):
            family = "edge_defense"
        elif 2 <= er <= 7 and 2 <= ec <= 7:
            family = "center_development"
        else:
            family = "development"
        return {
            "family": family,
            "start": [sr, sc],
            "end": [er, ec],
            "capture_count": len(action.captures),
            "promotes": promotes,
            "promotion_distance_before": distance_before,
            "promotion_distance_after": distance_after,
            "advances_to_promotion": distance_after < distance_before,
            "opens_back_rank": sr == back_rank and er != back_rank,
            "preserves_back_rank": sr != back_rank,
            "mobility_after": post_mobility,
            "mobility_player": post.current,
            "map_bin": f"square:{perspective_row},{canonical_col}",
            "center": 2 <= er <= 7 and 2 <= ec <= 7,
        }
