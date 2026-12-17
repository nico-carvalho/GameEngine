"""Solitaire view adapter."""

from __future__ import annotations

from typing import Any, Literal

from engine.game import Game
from games.solitaire.cards import SUITS
from games.solitaire.state import SolitaireAction, SolitaireState
from interface.render_types import SolitaireData
from interface.view_adapter import GameViewAdapter


class SolitaireView(GameViewAdapter):
    """Render Klondike state as public card piles."""

    game_type: Literal["solitaire"] = "solitaire"

    def render_data(
        self,
        game: Game,
        state: SolitaireState,
        viewer_pid: int,
    ) -> SolitaireData:
        return {
            "type": self.game_type,
            "rules_variant": getattr(game, "rules_variant", "unknown"),
            "turn": state.turn,
            "current_player": 0,
            "viewer_pid": viewer_pid,
            "stock_size": len(state.stock),
            "waste": [card.to_payload() for card in state.waste],
            "waste_top": state.waste[-1].to_payload() if state.waste else None,
            "foundations": {
                suit: {
                    "suit": suit,
                    "count": len(state.foundations[suit]),
                    "top": (
                        state.foundations[suit][-1].to_payload()
                        if state.foundations[suit]
                        else None
                    ),
                }
                for suit in SUITS
            },
            "tableau": [
                [
                    {
                        "face_up": entry.face_up,
                        "card": entry.card.to_payload() if entry.face_up else None,
                        "row": row_idx,
                        "col": col_idx,
                    }
                    for row_idx, entry in enumerate(col)
                ]
                for col_idx, col in enumerate(state.tableau)
            ],
            "foundation_count": state.foundation_count,
            "face_down_count": state.face_down_tableau_count,
            "lost_reason": state.lost_reason,
            "is_game_over": game.is_terminal(state),
            "is_won": state.is_won,
        }

    def action_schema(self, game: Game, state: SolitaireState) -> dict[str, Any]:
        if game.is_terminal(state):
            return {"type": "none"}
        return {
            "type": "solitaire_move",
            "draw_count": 3,
            "tableau_columns": 7,
        }

    def encode_action(
        self,
        state: SolitaireState,
        raw_action: dict[str, Any],
    ) -> SolitaireAction:
        kind = str(raw_action.get("kind", "")).upper()
        if kind == "DRAW_STOCK":
            action = SolitaireAction("DRAW_STOCK")
        elif kind == "RESET_STOCK":
            action = SolitaireAction("RESET_STOCK")
        elif kind == "WASTE_TO_FOUNDATION":
            action = SolitaireAction("WASTE_TO_FOUNDATION")
        elif kind == "TABLEAU_TO_FOUNDATION":
            action = SolitaireAction(
                "TABLEAU_TO_FOUNDATION",
                source_col=_int_field(raw_action, "source_col"),
            )
        elif kind == "WASTE_TO_TABLEAU":
            action = SolitaireAction(
                "WASTE_TO_TABLEAU",
                target_col=_int_field(raw_action, "target_col"),
            )
        elif kind == "FOUNDATION_TO_TABLEAU":
            action = SolitaireAction(
                "FOUNDATION_TO_TABLEAU",
                source_col=_suit_index(raw_action),
                target_col=_int_field(raw_action, "target_col"),
            )
        elif kind == "TABLEAU_TO_TABLEAU":
            action = SolitaireAction(
                "TABLEAU_TO_TABLEAU",
                source_col=_int_field(raw_action, "source_col"),
                target_col=_int_field(raw_action, "target_col"),
                count=_int_field(raw_action, "count"),
            )
        else:
            raise ValueError(f"Unknown solitaire action kind: {kind!r}")

        return action

    def legal_actions_payload(
        self,
        game: Game,
        state: SolitaireState,
    ) -> list[dict[str, Any]]:
        return [
            {
                "raw": _raw_action(action),
                "label": self.describe_action(game, action),
            }
            for action in game.legal_actions(state)
        ]

    def describe_action(self, game: Game, action: Any) -> str:
        return game.render_action(action)


def _raw_action(action: SolitaireAction) -> dict[str, Any]:
    raw: dict[str, Any] = {"kind": action.kind}
    if action.kind == "FOUNDATION_TO_TABLEAU":
        raw["source_suit"] = SUITS[action.source_col]
    elif action.source_col >= 0:
        raw["source_col"] = action.source_col
    if action.target_col >= 0:
        raw["target_col"] = action.target_col
    if action.count:
        raw["count"] = action.count
    return raw


def _int_field(raw_action: dict[str, Any], field: str) -> int:
    try:
        return int(raw_action[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Solitaire action needs integer {field!r}") from exc


def _suit_index(raw_action: dict[str, Any]) -> int:
    suit = raw_action.get("source_suit")
    if suit in SUITS:
        return SUITS.index(str(suit))
    return _int_field(raw_action, "source_col")
