"""Public browser adapter for international draughts."""

from __future__ import annotations

from typing import Any, Literal

from engine.game import Game
from games.checkers.state import CheckersAction, CheckersState
from interface.render_types import CheckersData
from interface.view_adapter import GameViewAdapter


class CheckersView(GameViewAdapter):
    game_type: Literal["checkers"] = "checkers"

    def render_data(self, game: Game, state: CheckersState, viewer_pid: int) -> CheckersData:
        return {
            "type": self.game_type,
            "board": [row[:] for row in state.board],
            "current_player": state.current,
            "viewer_pid": viewer_pid,
            "ply_count": state.ply_count,
            "non_progress_plies": state.non_progress_plies,
        }

    def action_schema(self, game: Game, state: CheckersState) -> dict[str, Any]:
        return {"type": "none"} if game.is_terminal(state) else {"type": "checkers_move"}

    def encode_action(self, state: CheckersState, raw_action: dict[str, Any]) -> CheckersAction:
        if raw_action.get("kind") != "MOVE":
            raise ValueError("Expected a MOVE action")
        path = tuple((int(square[0]), int(square[1])) for square in raw_action.get("path", []))
        captures = tuple(
            (int(square[0]), int(square[1])) for square in raw_action.get("captures", [])
        )
        return CheckersAction(path=path, captures=captures)

    def legal_actions_payload(self, game: Game, state: CheckersState) -> list[dict[str, Any]]:
        return [
            {
                "raw": {
                    "kind": "MOVE",
                    "path": [list(s) for s in action.path],
                    "captures": [list(s) for s in action.captures],
                },
                "label": self.describe_action(game, action),
            }
            for action in game.legal_actions(state)
        ]

    def describe_action(self, game: Game, action: CheckersAction) -> str:
        separator = " × " if action.captures else " → "
        return separator.join(f"{r},{c}" for r, c in action.path)
