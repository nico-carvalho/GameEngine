"""
Schotten Totten view adapter.

Serializes the game state into a renderer-friendly JSON structure and
decodes PLAY / CLAIM actions coming back from the JavaScript UI. Hidden
information (opponent's hand contents, deck order) is censored based on
the ``viewer_pid`` passed to :meth:`render_data`.
"""

from __future__ import annotations

from typing import Any, Dict, List

from engine.game import Game
from games.schotten_totten.cards import ClanCard
from games.schotten_totten.state import HAND_SIZE, NUM_FRONTIERS, SchottenTottenState
from interface.view_adapter import GameViewAdapter


def _card_json(card: ClanCard) -> Dict[str, Any]:
    return {"value": card.value, "color": card.color}


class SchottenTottenView(GameViewAdapter):
    """View adapter for Schotten Totten."""

    game_type = "schotten_totten"

    def render_data(
        self,
        game: Game,
        state: SchottenTottenState,
        viewer_pid: int,
    ) -> Dict[str, Any]:
        viewer_pid = 0 if viewer_pid not in (0, 1) else viewer_pid
        opp = 1 - viewer_pid
        cur = state.current_player_id

        frontiers: List[Dict[str, Any]] = []
        for f in state.frontiers:
            frontiers.append(
                {
                    "index": f.index,
                    "claimed_by": f.claimed_by,
                    "sides": {
                        "viewer": [_card_json(c) for c in f.sides[viewer_pid].cards],
                        "opponent": [_card_json(c) for c in f.sides[opp].cards],
                    },
                    "full": {
                        "viewer": f.sides[viewer_pid].is_full,
                        "opponent": f.sides[opp].is_full,
                    },
                }
            )

        return {
            "type": self.game_type,
            "turn": state.turn,
            "current_player": cur,
            "viewer_pid": viewer_pid,
            "opponent_pid": opp,
            "deck_size": len(state.deck),
            "hand_size": HAND_SIZE,
            "frontiers": frontiers,
            "hand": [_card_json(c) for c in state.hands[viewer_pid]],
            "opponent_hand_size": len(state.hands[opp]),
            "claim_pending": state._claim_pending,
            "draw_pending": state._draw_pending,
            "winner": state.winner,
            "claimed_counts": {
                0: sum(1 for f in state.frontiers if f.claimed_by == 0),
                1: sum(1 for f in state.frontiers if f.claimed_by == 1),
            },
        }

    def action_schema(
        self, game: Game, state: SchottenTottenState
    ) -> Dict[str, Any]:
        if state._draw_pending:
            return {"type": "chance"}

        pid = state.current_player_id
        return {
            "type": "card_to_frontier",
            "hand_size": len(state.hands[pid]),
            "num_frontiers": NUM_FRONTIERS,
        }

    def encode_action(
        self, state: SchottenTottenState, raw_action: Dict[str, Any]
    ) -> Any:
        kind = raw_action.get("kind")
        if kind == "PLAY":
            try:
                ci = int(raw_action["card_idx"])
                fi = int(raw_action["frontier_idx"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    "PLAY requires integer 'card_idx' and 'frontier_idx'"
                ) from exc
            return ("PLAY", ci, fi)
        if kind == "CLAIM":
            try:
                fi = int(raw_action["frontier_idx"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("CLAIM requires integer 'frontier_idx'") from exc
            return ("CLAIM", fi)
        if kind == "PASS_CLAIM":
            return ("PASS_CLAIM",)
        raise ValueError(f"Unknown Schotten Totten action kind: {kind!r}")

    def legal_actions_payload(
        self, game: Game, state: SchottenTottenState
    ) -> List[Dict[str, Any]]:
        payload: List[Dict[str, Any]] = []
        for a in game.legal_actions(state):
            if a[0] == "PLAY":
                _, ci, fi = a
                payload.append(
                    {
                        "raw": {"kind": "PLAY", "card_idx": ci, "frontier_idx": fi},
                        "label": f"Play card {ci} to frontier {fi}",
                    }
                )
            elif a[0] == "CLAIM":
                _, fi = a
                payload.append(
                    {
                        "raw": {"kind": "CLAIM", "frontier_idx": fi},
                        "label": f"Claim frontier {fi}",
                    }
                )
            elif a[0] == "PASS_CLAIM":
                payload.append(
                    {
                        "raw": {"kind": "PASS_CLAIM"},
                        "label": "Finish claims",
                    }
                )
        return payload

    def describe_action(self, game: Game, action: Any) -> str:
        if not isinstance(action, tuple) or not action:
            return str(action)
        kind = action[0]
        if kind == "PLAY":
            _, ci, fi = action
            return f"Play card #{ci} → F{fi}"
        if kind == "CLAIM":
            return f"Claim F{action[1]}"
        if kind == "PASS_CLAIM":
            return "Finish claims"
        if kind == "DRAW":
            card = action[1]
            return f"Draw {card.value}{card.color[0].upper()}"
        return str(action)
