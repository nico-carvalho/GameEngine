"""Fixed 4IR opening/midgame suites for deterministic benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

from games.four_in_a_row.game import FourInARowGame
from games.four_in_a_row.state import FourInARowState


@dataclass(frozen=True)
class OpeningPosition:
    """A legal pre-played 4IR position used as a benchmark start."""

    key: str
    moves: tuple[int, ...]
    description: str

    def build_state(self, game: FourInARowGame) -> FourInARowState:
        state = game.initial_state()
        for action in self.moves:
            if action not in game.legal_actions(state):
                raise ValueError(f"Illegal opening move {action} in {self.key}")
            game.apply_action(state, action)
            if game.is_terminal(state):
                raise ValueError(f"Opening {self.key} reaches terminal state")
        return state


STANDARD_OPENINGS: tuple[OpeningPosition, ...] = (
    OpeningPosition("empty", (), "Empty board."),
    OpeningPosition("center_reply", (3, 3), "Both players occupy the center."),
    OpeningPosition("left_right", (2, 4), "Symmetric near-center opening."),
    OpeningPosition("edge_center", (0, 3), "Edge opener against center reply."),
    OpeningPosition("take_horizontal_win", (0, 6, 1, 6, 2, 5), "Side to move can win at column 3."),
    OpeningPosition(
        "block_horizontal_win", (6, 0, 6, 1, 5, 2), "Side to move must block column 3."
    ),
    OpeningPosition("take_vertical_win", (3, 2, 3, 2, 3, 1), "Side to move can win vertically."),
    OpeningPosition(
        "block_vertical_win", (0, 3, 1, 3, 2, 3), "Side to move must block vertical column 3."
    ),
    OpeningPosition(
        "avoid_reply_win", (3, 2, 4, 2, 6, 2, 0, 5), "Unsafe moves allow an immediate reply win."
    ),
    OpeningPosition(
        "midgame_pressure", (3, 2, 3, 4, 2, 4, 4, 1, 1, 5), "Balanced non-terminal midgame."
    ),
)


OPENING_SUITES: dict[str, tuple[OpeningPosition, ...]] = {
    "standard": STANDARD_OPENINGS,
    "heuristic_final_v2": STANDARD_OPENINGS[2:],
    "tactical": STANDARD_OPENINGS[4:8],
}


def get_opening_suite(name: str) -> tuple[OpeningPosition, ...]:
    try:
        return OPENING_SUITES[name]
    except KeyError as exc:
        available = ", ".join(sorted(OPENING_SUITES))
        raise ValueError(f"Unknown 4IR opening suite {name!r}; available: {available}") from exc
