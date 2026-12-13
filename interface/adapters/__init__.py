"""Per-game view adapters for the visual interface."""

from interface.adapters.checkers_view import CheckersView
from interface.adapters.four_in_a_row_view import FourInARowView
from interface.adapters.kingdomino_view import KingdominoView
from interface.adapters.odin_view import OdinView
from interface.adapters.schotten_totten_view import SchottenTottenView
from interface.adapters.solitaire_view import SolitaireView

__all__ = [
    "CheckersView",
    "FourInARowView",
    "KingdominoView",
    "OdinView",
    "SchottenTottenView",
    "SolitaireView",
]
