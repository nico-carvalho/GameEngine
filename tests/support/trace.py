"""Match trace shared with the fresh-interpreter profiling check."""


class TraceObserver:
    def __init__(self):
        self.trace = []

    def on_match_start(self, *args):
        pass

    def on_decision(self, game, state, turn, player_id, action, *args):
        self.trace.append((turn, player_id, repr(action)))

    def on_chance(self, game, state, turn, action):
        self.trace.append((turn, "chance", repr(action)))

    def on_match_end(self, *args):
        pass
