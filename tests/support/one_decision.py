"""Deterministic single-decision fixture for promotion and training."""

from engine.game import Game, GameType


class OneDecision(Game):
    name = "Solitaire"
    num_players = 1
    game_type = GameType.SEQUENTIAL | GameType.PERFECT_INFORMATION | GameType.DETERMINISTIC

    def __init__(self, seed=0):
        self.seed = seed

    def initial_state(self):
        return [None]

    def clone_state(self, state):
        return list(state)

    def current_player(self, state):
        return 0

    def legal_actions(self, state):
        return [0, 1] if state[0] is None else []

    def is_terminal(self, state):
        return state[0] is not None

    def rewards(self, state):
        return {0: float(state[0] == 1 and self.seed % 4 != 0)}

    def apply_action(self, state, action):
        old = state[0]
        state[0] = action
        return old

    def undo_action(self, state, token):
        state[0] = token
