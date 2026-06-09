"""
4-in-a-row view adapter: grid JSON + click column to drop a disc.
"""

from __future__ import annotations

from typing import Any

from engine.game import Game
from games.four_in_a_row.state import FourInARowState
from interface.view_adapter import GameViewAdapter


class FourInARowView(GameViewAdapter):
    """View adapter for 4-in-a-row (Connect 4)."""

    game_type = "four_in_a_row"

    def render_data(
        self,
        game: Game,
        state: FourInARowState,
        viewer_pid: int,
    ) -> dict[str, Any]:
        return {
            "type": self.game_type,
            "turn": 0,  # shell shows payload.turn; session fills from history
            "rows": state.rows,
            "cols": state.cols,
            "connect": state.connect,
            "grid": [row[:] for row in state.grid],
            "current_player": state.current,
            "viewer_pid": viewer_pid,
            "winner": state.winner,
            "is_draw": state.is_draw,
            "is_game_over": state.is_over,
        }

    def action_schema(
        self, game: Game, state: FourInARowState
    ) -> dict[str, Any]:
        if state.is_over:
            return {"type": "none"}
        return {
            "type": "drop_column",
            "cols": state.cols,
        }

    def encode_action(self, state: FourInARowState, raw_action: dict[str, Any]) -> int:
        kind = raw_action.get("kind", "DROP")
        if kind not in ("DROP", "drop"):
            raise ValueError("Expected kind DROP for 4-in-a-row")
        try:
            col = int(raw_action["column"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("DROP needs integer 'column'") from exc
        if col not in state.legal_moves():
            raise ValueError(f"Column {col} is not a legal move")
        return col

    def legal_actions_payload(
        self, game: Game, state: FourInARowState
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for col in game.legal_actions(state):
            out.append(
                {
                    "raw": {"kind": "DROP", "column": col},
                    "label": f"Col {col}",
                }
            )
        return out

    def describe_action(self, game: Game, action: Any) -> str:
        return f"Col {int(action)}"
