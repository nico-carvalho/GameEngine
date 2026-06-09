"""
GameViewAdapter abstract base class.

Each game in the framework provides a ``GameViewAdapter`` subclass that
converts its native ``Game`` / state objects into JSON-serializable
payloads consumable by the JavaScript renderers, and translates incoming
JSON actions back into the ``Game.apply_action`` tuples.

The adapter is the only per-game Python code required by the visual
interface — everything else (session lifecycle, agent management,
replay, leaderboard) lives in the shared shell.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from engine.game import Game


class GameViewAdapter(ABC):
    """Converts a game's state into structured data for the renderer.

    Subclasses implement three required methods:

    * :meth:`render_data` — full visual state for a viewer player.
    * :meth:`action_schema` — how the UI should present the action picker.
    * :meth:`encode_action` — decode a JSON action from the client.

    Additional optional helpers cover action descriptions and legal-move
    summaries for tooltips/highlighting.
    """

    #: Short identifier used by the renderer registry on the frontend.
    #: Must match the ``type`` field produced by :meth:`render_data`.
    game_type: str = "generic"

    # ------------------------------------------------------------------
    # Core serialization
    # ------------------------------------------------------------------

    @abstractmethod
    def render_data(
        self,
        game: Game,
        state: Any,
        viewer_pid: int,
    ) -> Dict[str, Any]:
        """Return a JSON-serializable dict describing the visual state.

        Args:
            game: The game rules.
            state: Current game state.
            viewer_pid: Player id viewing the state (hidden info is
                censored based on this).

        Returns:
            A dict that MUST include a ``"type"`` key matching
            :attr:`game_type` so the frontend router can pick the right
            renderer.
        """
        ...

    @abstractmethod
    def action_schema(self, game: Game, state: Any) -> Dict[str, Any]:
        """Describe how the user selects an action.

        Returns a schema (e.g. ``{"type": "card_to_frontier"}``) that
        the frontend uses to build the action picker. The schema is
        opaque to the shell; only the matching renderer needs to
        understand it.
        """
        ...

    @abstractmethod
    def encode_action(self, state: Any, raw_action: Dict[str, Any]) -> Any:
        """Convert a JSON action from the frontend into a ``Game`` action.

        Args:
            state: Current game state (for resolving hand indices etc.).
            raw_action: JSON payload sent by the renderer.

        Returns:
            The action tuple expected by ``Game.apply_action``.

        Raises:
            ValueError: If the JSON payload is malformed.
        """
        ...

    # ------------------------------------------------------------------
    # Optional helpers
    # ------------------------------------------------------------------

    def describe_action(self, game: Game, action: Any) -> str:
        """Human-readable string for the action history sidebar.

        Defaults to ``game.render_action`` — override if a cleaner UI
        description is desirable.
        """
        return game.render_action(action)

    def legal_actions_payload(
        self, game: Game, state: Any
    ) -> List[Dict[str, Any]]:
        """Return a list of legal actions in JSON form.

        Each entry is a ``{"raw": <JSON action>, "label": <str>}`` dict.
        The default implementation encodes actions using
        :meth:`describe_action` with a tuple-indexed JSON fallback. Games
        that want richer action pickers override this.
        """
        actions = game.legal_actions(state)
        payload: List[Dict[str, Any]] = []
        for a in actions:
            payload.append(
                {
                    "raw": self._default_action_payload(a),
                    "label": self.describe_action(game, a),
                }
            )
        return payload

    def _default_action_payload(self, action: Any) -> Dict[str, Any]:
        """Convert an action tuple to a generic JSON payload."""
        if isinstance(action, tuple) and action:
            kind = action[0]
            return {"kind": str(kind), "args": [self._coerce(a) for a in action[1:]]}
        return {"kind": "RAW", "args": [self._coerce(action)]}

    @staticmethod
    def _coerce(value: Any) -> Any:
        """Best-effort conversion of a Python value to JSON primitives."""
        if isinstance(value, (int, float, str, bool)) or value is None:
            return value
        if isinstance(value, (list, tuple)):
            return [GameViewAdapter._coerce(v) for v in value]
        if isinstance(value, dict):
            return {str(k): GameViewAdapter._coerce(v) for k, v in value.items()}
        return repr(value)
