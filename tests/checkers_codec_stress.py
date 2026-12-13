"""Reproducible codec stress: python -m tests.checkers_codec_stress (not exhaustive)."""

import json
import random
from collections import Counter

from games.checkers.game import CheckersGame
from games.checkers.state import P0_KING, P1_KING, CheckersState


def main():
    rng = random.Random(20260911)
    squares = [(r, c) for r in range(10) for c in range(10) if (r + c) % 2]
    game = CheckersGame()
    collisions = 0
    maximum = 0
    for _ in range(10000):
        own, other = rng.randint(1, 8), rng.randint(1, 8)
        cells = rng.sample(squares, own + other)
        board = [[0] * 10 for _ in range(10)]
        for index, (r, c) in enumerate(cells):
            board[r][c] = P0_KING if index < own else P1_KING
        state = CheckersState(board=board)
        actions = game.legal_actions(state)
        maximum = max(maximum, len(actions))
        collisions += any(
            count > 1 for count in Counter((a.path[0], a.path[-1]) for a in actions).values()
        )
        codes = [game.action_to_int(state, a) for a in actions]
        assert len(codes) == len(set(codes))
        for action, code in zip(actions, codes, strict=True):
            assert 0 <= code < game.num_distinct_actions
            assert game.int_to_action(state, code) == action
    print(
        json.dumps(
            {
                "seed": 20260911,
                "boards": 10000,
                "same_endpoint_positions": collisions,
                "maximum_legal_actions": maximum,
                "all_codes_valid": True,
            }
        )
    )


if __name__ == "__main__":
    main()
