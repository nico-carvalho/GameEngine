"""Builders for legal Klondike test positions."""

from games.solitaire.cards import SUITS
from games.solitaire.state import NUM_TABLEAU_COLUMNS, SolitaireState


def _empty_state() -> SolitaireState:
    return SolitaireState(
        tableau=[[] for _ in range(NUM_TABLEAU_COLUMNS)],
        stock=[],
        waste=[],
        foundations={suit: [] for suit in SUITS},
    )
