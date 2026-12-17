from unittest.mock import patch

from agents.base import Agent, SearchStats
from agents.determinization import DeterminizationWrapper
from agents.tree_search_agent import AlphaBetaAgent
from games.four_in_a_row.game import FourInARowGame
from games.solitaire.game import SolitaireGame
from games.solitaire.state import TableauCard
from strategy.observer import _safe_search_stats


def test_voted_action_and_aggregate_work_reach_atlas_instead_of_last_world():
    class Teacher(Agent):
        calls = 0

        def select_action(self, game, state):
            self.action = [0, 0, 1][self.calls]
            self.calls += 1
            return self.action

        def last_search_stats(self):
            return SearchStats(
                label="teacher",
                iterations=self.calls,
                principal_variation=[self.action, 6],
                root_value=0.9,
                extra={"node_count": 10 * self.calls, "timed_out": self.calls == 2},
            )

    game = FourInARowGame()
    wrapper = DeterminizationWrapper(Teacher(), num_worlds=3, seed=19)
    chosen = wrapper.select_action(game, game.initial_state())
    stats = wrapper.last_search_stats()
    assert chosen == 0 and stats.principal_variation == [0] and stats.root_value is None
    assert stats.iterations == 6 and stats.extra["node_count"] == 60
    assert stats.extra["physical_searches"] == stats.extra["logical_worlds"] == 3
    assert stats.extra["timed_out"]
    payload = _safe_search_stats(stats, chosen)
    assert payload["principal_variation"] == [0]
    assert next(row for row in payload["action_scores"] if row["action"] == 0)["visits"] == 2
    unknown_teacher = Teacher()
    with patch.object(
        unknown_teacher, "last_search_stats", return_value=SearchStats(label="unknown")
    ):
        unknown = DeterminizationWrapper(unknown_teacher, num_worlds=2, seed=19)
        unknown.select_action(game, game.initial_state())
    assert unknown.last_search_stats().extra["timed_out"] is None
    assert unknown.last_search_stats().extra["node_count_missing"] == 2
    assert all(world["timed_out"] is None for world in unknown.last_search_stats().extra["worlds"])


def test_only_vetted_singleton_search_collapses_and_sampler_stream_is_preserved():
    game = SolitaireGame(seed=19)
    singleton = game.initial_state()
    singleton.tableau = [
        [TableauCard(entry.card, True) for entry in col] for col in singleton.tableau
    ]
    singleton.stock_order_known = True
    singleton.invalidate_key_caches()
    assert game.determinization_is_unique(singleton, 0)
    early = game.initial_state()
    assert not game.determinization_is_unique(early, 0)
    for state, timed, expected in [(singleton, False, 1), (early, False, 8), (singleton, True, 8)]:
        inner = AlphaBetaAgent(depth=1, time_limit_sec=0.001 if timed else None)
        wrapper = DeterminizationWrapper(inner, num_worlds=8, seed=19)
        baseline_rng = wrapper._rng.getstate()
        with patch.object(inner, "select_action", wraps=inner.select_action) as calls:
            action = wrapper.select_action(game, state)
            assert calls.call_count == expected
        assert action in game.legal_actions(state)
        assert wrapper.last_search_stats().extra["physical_searches"] == expected
        assert wrapper.last_search_stats().extra["logical_worlds"] == 8
        import random

        stream = random.Random()
        stream.setstate(baseline_rng)
        for _ in range(8):
            game.sample_determinization(state, 0, stream)
        assert stream.getstate() == wrapper._rng.getstate()


def test_filtered_root_survives_child_first_and_undo(monkeypatch):
    game = FourInARowGame()
    monkeypatch.setattr(game, "equivalent_search_actions", lambda s, p, a: a[:2])

    class Probe(Agent):
        def select_action(self, g, s):
            undo = g.apply_action(s, 0)
            assert g.legal_actions(s) == list(range(7))
            g.undo_action(s, undo)
            assert g.legal_actions(s) == g.legal_actions(s) == [0, 1]
            return 1

    wrapper = DeterminizationWrapper(
        Probe("probe"), num_worlds=2, seed=2, action_policy_mode="filtered"
    )
    assert wrapper.select_action(game, game.initial_state()) == 1
