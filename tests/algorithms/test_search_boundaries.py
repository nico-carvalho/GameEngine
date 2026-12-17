import random

import pytest

from agents.is_puct_agent import InformationSetPUCTAgent
from algorithms.mcts.node import MCTSNode
from algorithms.mcts.search import MCTSSearch
from algorithms.minimax.search import SearchContext, alphabeta_root_scores
from engine.game import Game
from games.four_in_a_row.game import FourInARowGame


@pytest.mark.parametrize("column", [0, 6])
def test_unknown_directional_evaluator_tt_matches_uncached(column):
    game = FourInARowGame()
    state = game.initial_state()

    def evaluator(_game, position, player):
        return sum(row[column] == player + 1 for row in position.grid) / 6

    results = [
        alphabeta_root_scores(game, state, 2, evaluator=evaluator, use_transposition_table=enabled)
        for enabled in (False, True)
    ]
    assert results[0].chosen_action == results[1].chosen_action == column
    assert {a: score.value for a, score in results[0].action_scores.items()} == {
        a: score.value for a, score in results[1].action_scores.items()
    }
    assert SearchContext.build(game).evaluator_symmetry_invariant
    assert not SearchContext.build(game, evaluator).evaluator_symmetry_invariant


def test_is_puct_particles_retain_physical_orientation_across_mirrors():
    game = FourInARowGame()
    agent = InformationSetPUCTAgent(iterations=12, seed=19)
    left, right = game.initial_state(), game.initial_state()
    for _ in range(6):
        game.apply_action(left, 0)
        game.apply_action(right, 6)
    assert game.state_key(left) == game.state_key(right)
    assert game.information_state_key(left, 0) != game.information_state_key(right, 0)
    for state in (left, right, left):
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state)
        assert all(
            game.tree_reuse_key(sample.state) == game.tree_reuse_key(state)
            for sample in agent._particles
        )


class WeightedChance(Game):
    name = "weighted chance"
    num_players = 2

    def initial_state(self):
        return [None]

    def clone_state(self, state):
        return list(state)

    def current_player(self, state):
        return 0

    def legal_actions(self, state):
        return []

    def is_terminal(self, state):
        return state[0] is not None

    def is_chance_node(self, state):
        return state[0] is None

    def chance_outcomes(self, state):
        return [("rare", 0.01), ("common", 0.99), ("zero", 0.0)]

    def apply_action(self, state, action):
        old = state[0]
        state[0] = action
        return old

    def undo_action(self, state, token):
        state[0] = token

    def rewards(self, state):
        return {0: float(state[0] == "common"), 1: float(state[0] != "common")}


def test_chance_expansion_samples_full_distribution_on_every_visit():
    game = WeightedChance()
    search = MCTSSearch(iterations=2, seed=19)
    node = MCTSNode(
        None,
        None,
        0,
        ["rare", "common", "zero"],
        is_chance=True,
        chance_probs=dict(game.chance_outcomes(game.initial_state())),
    )
    thresholds = iter([0.5, 0.8, 0.001])
    search._rng.random = lambda: next(thresholds)
    selected = []
    for _ in range(3):
        selected.append(search._expand(game, game.initial_state(), node).action)
    assert selected == ["common", "common", "rare"]
    assert [child.action for child in node.children] == ["common", "rare"]
    search._rng = random.Random(123)
    visits = [search._expand(game, game.initial_state(), node).action for _ in range(5000)]
    assert visits.count("common") / len(visits) == pytest.approx(0.99, abs=0.005)
    assert "zero" not in visits
