"""
Odin view adapter.

Serializes the climbing/shedding card state:

* the viewer's hand (other hands are represented by their card count),
* the trick table (cards + combined value),
* per-player scores, the round/trick counters, and the phase label.

Handles both ``PLAY`` (list of card tuples) and ``KEEP`` (single card)
actions plus ``PASS``.
"""

from __future__ import annotations

from typing import Any, Dict, List

from engine.game import Game
from games.odin.cards import COLOR_NAMES, Card
from games.odin.state import OdinState, Phase
from interface.view_adapter import GameViewAdapter


def _card_json(card: Card) -> Dict[str, Any]:
    value, color = card
    return {
        "value": value,
        "color": COLOR_NAMES[color],
        "color_index": color,
    }


def _cards_json(cards: List[Card]) -> List[Dict[str, Any]]:
    return [_card_json(c) for c in cards]


class OdinView(GameViewAdapter):
    """View adapter for Odin."""

    game_type = "odin"

    def render_data(
        self,
        game: Game,
        state: OdinState,
        viewer_pid: int,
    ) -> Dict[str, Any]:
        viewer_pid = max(0, min(viewer_pid, state.num_players - 1))

        hands = []
        for pid in range(state.num_players):
            hand = state.hands[pid]
            entry: Dict[str, Any] = {
                "player_id": pid,
                "hand_size": len(hand),
                "score": state.scores[pid],
                "is_current": pid == state.current_player,
                "is_viewer": pid == viewer_pid,
                "is_last_player": pid == state.last_player,
            }
            if pid == viewer_pid:
                entry["cards"] = _cards_json(hand)
            hands.append(entry)

        pending: List[Dict[str, Any]] = []
        if state.phase == Phase.KEEP and state.current_player == viewer_pid:
            pending = _cards_json(state.pending_old_cards)

        return {
            "type": self.game_type,
            "turn": state.turn,
            "round": state.round_num,
            "phase": state.phase.value,
            "current_player": state.current_player,
            "viewer_pid": viewer_pid,
            "num_players": state.num_players,
            "point_limit": state.point_limit,
            "scores": list(state.scores),
            "hands": hands,
            "table": _cards_json(state.table),
            "table_value": state.table_value,
            "table_size": len(state.table),
            "consecutive_passes": state.consecutive_passes,
            "last_player": state.last_player,
            "pending_old_cards": pending,
            "discard_size": len(state.discard_pile),
            "winner": state.winner,
            "is_game_over": state.phase == Phase.GAME_OVER,
        }

    def action_schema(
        self, game: Game, state: OdinState
    ) -> Dict[str, Any]:
        if state.phase == Phase.DEALING:
            return {"type": "chance"}
        if state.phase == Phase.KEEP:
            return {
                "type": "keep_card",
                "options": _cards_json(state.pending_old_cards),
            }
        if state.phase == Phase.GAME_OVER:
            return {"type": "none"}
        return {
            "type": "play_or_pass",
            "table_count": len(state.table),
            "table_value": state.table_value,
            "can_pass": len(state.table) > 0
            or not game.legal_actions(state)
            or all(a[0] == "PASS" for a in game.legal_actions(state)),
        }

    def encode_action(
        self, state: OdinState, raw_action: Dict[str, Any]
    ) -> Any:
        kind = raw_action.get("kind")
        if kind == "PASS":
            return ("PASS",)
        if kind == "PLAY":
            cards = raw_action.get("cards") or []
            tup = tuple(sorted(_parse_card(c) for c in cards))
            return ("PLAY", tup)
        if kind == "KEEP":
            card = raw_action.get("card")
            if card is None:
                raise ValueError("KEEP requires 'card'")
            return ("KEEP", _parse_card(card))
        raise ValueError(f"Unknown Odin action kind: {kind!r}")

    def legal_actions_payload(
        self, game: Game, state: OdinState
    ) -> List[Dict[str, Any]]:
        payload: List[Dict[str, Any]] = []
        for a in game.legal_actions(state):
            if a[0] == "PASS":
                payload.append({"raw": {"kind": "PASS"}, "label": "Pass"})
            elif a[0] == "PLAY":
                cards = a[1]
                payload.append(
                    {
                        "raw": {
                            "kind": "PLAY",
                            "cards": _cards_json(list(cards)),
                        },
                        "label": "Play " + ", ".join(
                            f"{c[0]}{COLOR_NAMES[c[1]][0].upper()}" for c in cards
                        ),
                    }
                )
            elif a[0] == "KEEP":
                card = a[1]
                payload.append(
                    {
                        "raw": {"kind": "KEEP", "card": _card_json(card)},
                        "label": f"Keep {card[0]}{COLOR_NAMES[card[1]][0].upper()}",
                    }
                )
        return payload

    def describe_action(self, game: Game, action: Any) -> str:
        if not isinstance(action, tuple) or not action:
            return str(action)
        kind = action[0]
        if kind == "PASS":
            return "Pass"
        if kind == "PLAY":
            cards = action[1]
            label = " ".join(
                f"{c[0]}{COLOR_NAMES[c[1]][0].upper()}" for c in cards
            )
            return f"Play [{label}]"
        if kind == "KEEP":
            c = action[1]
            return f"Keep {c[0]}{COLOR_NAMES[c[1]][0].upper()}"
        if kind == "DEAL":
            c = action[1]
            return f"Deal {c[0]}{COLOR_NAMES[c[1]][0].upper()}"
        return str(action)


def _parse_card(raw: Any) -> Card:
    """Accept ``{value, color}`` dicts or ``[value, color_index]`` pairs."""
    if isinstance(raw, dict):
        value = int(raw["value"])
        color = raw.get("color_index")
        if color is None:
            color_name = raw.get("color")
            if color_name is None:
                raise ValueError("Card requires 'color_index' or 'color'")
            try:
                color = COLOR_NAMES.index(str(color_name))
            except ValueError as exc:
                raise ValueError(f"Unknown color: {color_name!r}") from exc
        return (value, int(color))
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return (int(raw[0]), int(raw[1]))
    raise ValueError(f"Unexpected card payload: {raw!r}")
