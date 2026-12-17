from __future__ import annotations

from typing import Any

from agents.is_puct_agent import InformationSetPUCTAgent
from algorithms.mcts.search import MCTSSearch
from algorithms.minimax.search import alphabeta_search, minimax_root_scores
from engine.game import Game, GameType


class _TreeGame(Game[dict[str, Any], str]):
    def __init__(self, tree, rewards, players, *, general_sum=False, heuristics=None):
        self.tree = tree
        self._rewards = rewards
        self.players = players
        self.heuristics = heuristics or {}
        self._general_sum = general_sum

    @property
    def name(self):
        return "test tree"

    @property
    def num_players(self):
        return 2

    @property
    def game_type(self):
        reward_type = GameType.GENERAL_SUM if self._general_sum else GameType.ZERO_SUM
        return (
            GameType.SEQUENTIAL
            | GameType.PERFECT_INFORMATION
            | GameType.DETERMINISTIC
            | reward_type
        )

    def initial_state(self):
        return {"node": "root"}

    def clone_state(self, state):
        return dict(state)

    def current_player(self, state):
        return self.players.get(state["node"], 0)

    def legal_actions(self, state):
        return list(self.tree.get(state["node"], {}))

    def apply_action(self, state, action):
        old = state["node"]
        state["node"] = self.tree[old][action]
        return old

    def undo_action(self, state, undo_token):
        state["node"] = undo_token

    def is_terminal(self, state):
        return state["node"] in self._rewards

    def rewards(self, state):
        return self._rewards.get(state["node"], {0: 0.0, 1: 0.0})

    def heuristic(self, state, player_id):
        return self.heuristics.get((state["node"], player_id), 0.0)


def test_terminal_rewards_are_compared_in_heuristic_utility_domain():
    game = _TreeGame(
        {"root": {"lose": "lost", "continue": "uncertain"}},
        {"lost": {0: 0.0, 1: 1.0}},
        {"root": 0, "uncertain": 1},
        heuristics={("uncertain", 0): -0.5},
    )

    result = minimax_root_scores(game, game.initial_state(), depth=1)

    assert result.chosen_action == "continue"
    assert result.action_scores["lose"].value == -1.0
    assert result.metadata["value_domain"] == "utility"


def test_alphabeta_handles_consecutive_turns_for_same_player():
    game = _TreeGame(
        {
            "root": {"double_turn": "again", "draw": "drawn"},
            "again": {"win": "won", "blunder": "lost"},
        },
        {
            "won": {0: 1.0, 1: 0.0},
            "lost": {0: 0.0, 1: 1.0},
            "drawn": {0: 0.5, 1: 0.5},
        },
        {"root": 0, "again": 0},
    )

    assert alphabeta_search(game, game.initial_state(), depth=2) == "double_turn"


def test_two_player_general_sum_uses_each_players_own_objective():
    game = _TreeGame(
        {
            "root": {"cooperate": "a", "safe": "b"},
            "a": {"mutual": "a1", "harm": "a2"},
            "b": {"good": "b1", "poor": "b2"},
        },
        {
            "a1": {0: 0.9, 1: 0.9},
            "a2": {0: 0.1, 1: 0.1},
            "b1": {0: 0.5, 1: 0.8},
            "b2": {0: 0.4, 1: 0.2},
        },
        {"root": 0, "a": 1, "b": 1},
        general_sum=True,
    )

    assert alphabeta_search(game, game.initial_state(), depth=2) == "cooperate"


class _ExactChanceGame(_TreeGame):
    @property
    def game_type(self):
        return (
            GameType.SEQUENTIAL
            | GameType.PERFECT_INFORMATION
            | GameType.STOCHASTIC
            | GameType.ZERO_SUM
        )

    def is_chance_node(self, state):
        return state["node"] == "chance"

    def chance_outcomes(self, state):
        return [("win", 1.0)]

    def chance_outcomes_bucketed(self, state):
        raise AssertionError("default search must not use approximate buckets")


def test_default_search_uses_exact_chance_distribution():
    game = _ExactChanceGame(
        {"root": {"go": "chance"}, "chance": {"win": "won"}},
        {"won": {0: 1.0, 1: 0.0}},
        {"root": 0, "chance": 0},
    )

    assert alphabeta_search(game, game.initial_state(), depth=2) == "go"


def test_fast_mcts_stops_when_root_confidence_intervals_separate():
    game = _TreeGame(
        {"root": {"win": "won", "lose": "lost"}},
        {"won": {0: 1.0, 1: 0.0}, "lost": {0: 0.0, 1: 1.0}},
        {"root": 0},
    )

    result = MCTSSearch(
        iterations=100,
        adaptive_stopping=True,
        seed=1,
    ).search_result(game, game.initial_state())

    assert result.chosen_action == "win"
    assert result.simulation_count < 100
    assert result.metadata["early_stopped"] is True


def test_fast_is_puct_stops_when_root_confidence_intervals_separate():
    game = _TreeGame(
        {"root": {"win": "won", "lose": "lost"}},
        {"won": {0: 1.0, 1: 0.0}, "lost": {0: 0.0, 1: 1.0}},
        {"root": 0},
    )
    agent = InformationSetPUCTAgent(
        iterations=100,
        adaptive_stopping=True,
        seed=1,
    )

    assert agent.select_action(game, game.initial_state()) == "win"
    result = agent.last_search_result()
    assert result is not None
    assert result.simulation_count < 100
    assert result.metadata["early_stopped"] is True
