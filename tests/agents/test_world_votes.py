"""Regression coverage from tests/test_packet_review_regressions.py at 11ff0c4."""

import pytest

from agents.determinization import DeterminizationWrapper
from agents.random_agent import RandomAgent
from games.four_in_a_row.game import FourInARowGame
from rl.search_data import SearchDataConfig, generate_search_data


def test_search_data_uses_all_world_votes_and_stable_tie_break():
    class VotingTeacher(RandomAgent):
        calls = 0

        def select_action(self, game, state):
            self.calls += 1
            actions = game.legal_actions(state)
            return actions[int(len(actions) > 1 and self.calls % 3 == 0)]

    def factory(pid, seed):
        return DeterminizationWrapper(VotingTeacher(seed=seed), num_worlds=3, seed=seed)

    rows, _ = generate_search_data(FourInARowGame(), factory, config=SearchDataConfig(seed=19))
    assert rows[0].policy_target == pytest.approx([2 / 3, 1 / 3, 0, 0, 0, 0, 0])
    assert rows[0].metadata["target_source"] == "world_votes"
    tied = DeterminizationWrapper(VotingTeacher(seed=19), num_worlds=2, seed=19)
    tied.inner.calls = 2
    game = FourInARowGame()
    assert tied.select_action(game, game.initial_state()) == 1
