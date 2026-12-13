from unittest.mock import patch

import pytest

from algorithms.minimax.search import (
    _SearchControl,
    _SearchTimeout,
    alphabeta_iterative_deepening,
    alphabeta_root_scores,
    alphabeta_search,
    minimax_root_scores,
    minimax_search,
)
from engine.game import Game
from games.four_in_a_row.game import FourInARowGame


class ChanceTree(Game):
    name = "search regression tree"
    num_players = 2
    children = {
        "root": ["safe", "chance"],
        "chance": ["low", "high"],
        "low": ["lo1", "lo2"],
        "high": ["hi1", "hi2"],
    }
    values = {"safe": 0.4, "lo1": 0.3, "lo2": -1.0, "hi1": 0.9, "hi2": 0.9}

    def initial_state(self):
        return ["root"]

    def clone_state(self, state):
        return list(state)

    def current_player(self, state):
        return 0 if state[0] == "root" else 1

    def legal_actions(self, state):
        return self.children.get(state[0], [])

    def apply_action(self, state, action):
        old = state[0]
        state[0] = action
        return old

    def undo_action(self, state, token):
        state[0] = token

    def is_terminal(self, state):
        return state[0] in self.values

    def is_chance_node(self, state):
        return state[0] == "chance"

    def chance_outcomes(self, state):
        return [("low", 0.5), ("high", 0.5)]

    def rewards(self, state):
        value = self.values[state[0]]
        return {0: (value + 1) / 2, 1: (1 - value) / 2}

    def heuristic(self, state, player_id):
        return 0.0


@pytest.mark.parametrize(
    "search", [alphabeta_search, alphabeta_root_scores, minimax_search, minimax_root_scores]
)
def test_search_unwinds_evaluator_exception(search):
    game = FourInARowGame()
    state = game.initial_state()
    before = game.state_key(state)

    def fail(*args):
        raise RuntimeError("injected evaluator failure")

    with pytest.raises(RuntimeError, match="injected"):
        search(game, state, depth=3, evaluator=fail)
    assert game.state_key(state) == before
    assert state._move_count == 0


@pytest.mark.parametrize("expire_at", [1, 4, 20])
def test_timeout_restores_board_and_labels_partial_scores(expire_at):
    game = FourInARowGame()
    state = game.initial_state()

    def expire(control):
        control.calls = getattr(control, "calls", 0) + 1
        if control.calls == expire_at:
            control.timed_out = True
            raise _SearchTimeout

    with patch.object(_SearchControl, "check_deadline", expire):
        result = alphabeta_root_scores(game, state, depth=4)
    assert state._move_count == 0
    assert result.chosen_action in game.legal_actions(state)
    assert result.metadata["timed_out"]
    assert result.metadata["completed_depth"] == 0
    if expire_at == 1:
        assert result.root_value is None
        assert not result.action_scores


def test_chance_children_do_not_average_bounds():
    game = ChanceTree()
    for exact in (True, False):
        result = alphabeta_root_scores(game, game.initial_state(), 4, exact_root_scores=exact)
        assert result.chosen_action == "safe"
        assert result.action_scores["chance"].value == pytest.approx(-0.05)


def test_root_values_are_exact_or_explicit_bounds():
    game = ChanceTree()
    game.children = {"root": ["safe", "low"], "low": ["lo1", "lo2"]}
    exact = alphabeta_root_scores(game, game.initial_state(), 4)
    pruned = alphabeta_root_scores(game, game.initial_state(), 4, exact_root_scores=False)
    assert exact.action_scores["low"].value == -1
    assert exact.action_scores["low"].bound == "exact"
    assert pruned.action_scores["low"].bound == "upper"


def test_immediate_iterative_timeout_has_no_fabricated_depth_or_value():
    game = FourInARowGame()
    result = alphabeta_iterative_deepening(game, game.initial_state(), 4, time_limit_sec=0)
    assert result.root_value is None
    assert result.metadata["completed_depth"] == 0
    assert result.metadata["timed_out"]


@pytest.mark.parametrize("reverse", [False, True])
def test_unequal_chance_weights_and_order_match_reference(reverse):
    game = ChanceTree()
    outcomes = [("low", 0.9), ("high", 0.1)]
    game.chance_outcomes = lambda _state: list(reversed(outcomes)) if reverse else outcomes
    result = alphabeta_root_scores(game, game.initial_state(), 4)
    assert result.action_scores["chance"].value == pytest.approx(-0.81)
    assert result.root_value == pytest.approx(0.4)


def test_deeper_timeout_retains_completed_iteration_and_strict_json(monkeypatch):
    import json
    from dataclasses import asdict

    from algorithms.minimax import search as module

    game = FourInARowGame()
    original = module.alphabeta_root_scores
    completed = original(game, game.initial_state(), 1)

    def expire_deeper(game, state, depth, **kwargs):
        if depth > 1:
            kwargs["time_limit_sec"] = 0
        return original(game, state, depth, **kwargs)

    monkeypatch.setattr(module, "alphabeta_root_scores", expire_deeper)
    result = module.alphabeta_iterative_deepening(game, game.initial_state(), 3)
    assert result.metadata["completed_depth"] == 1
    assert result.metadata["timed_out"]
    assert result.root_value == completed.root_value
    assert result.chosen_action == completed.chosen_action
    json.dumps(asdict(result), allow_nan=False)


def test_selected_root_coverage_cannot_enter_teacher_or_belief(monkeypatch):
    import json
    from dataclasses import asdict

    from agents.belief_alphabeta_agent import BeliefAlphaBetaAgent
    from rl.search_data import _targets_from_result

    game = FourInARowGame()
    state = game.initial_state()
    monkeypatch.setattr(game, "search_actions", lambda state, player, actions: actions[:2])
    partial = alphabeta_root_scores(game, state, 1, action_policy_mode="pruned")
    assert partial.metadata["selected_root_scores_complete"]
    assert not partial.metadata["root_scores_complete"]
    assert (
        _targets_from_result(
            game, state, partial, game.legal_actions_mask(state), partial.chosen_action, 0.25
        )
        is None
    )
    monkeypatch.setattr(
        "agents.belief_alphabeta_agent.alphabeta_root_scores", lambda *a, **k: partial
    )
    agent = BeliefAlphaBetaAgent(depth=1, num_worlds=1)
    assert agent.select_action(game, state) in game.legal_actions(state)
    assert agent.last_search_result().metadata["samples_used"] == 0
    json.dumps(asdict(agent.last_search_result()), allow_nan=False)


def test_terminal_roots_have_no_action_or_invented_fallback():
    import json
    from dataclasses import asdict

    game = FourInARowGame()
    state = game.initial_state()
    for action in (0, 6, 1, 6, 2, 5, 3):
        game.apply_action(state, action)
    for search in (alphabeta_root_scores, minimax_root_scores):
        result = search(game, state, 2)
        assert result.chosen_action is None
        assert result.root_value == game.terminal_utility(state, game.current_player(state))
        json.dumps(asdict(result), allow_nan=False)
