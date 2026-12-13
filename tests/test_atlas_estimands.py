from agents.tree_search_agent import AlphaBetaAgent
from games.registry import make_game
from strategy.analysis import _observed_maps, _opening_observed_effects
from strategy.observer import _safe_search_stats
from strategy.runner import StrategyRunner
from strategy.types import StrategyExperimentSpec


def test_constant_opening_cannot_explain_seat():
    rows = [
        dict(
            intervention=False,
            holdout=False,
            match_id=str(s),
            turn=j,
            player_id=j,
            instruments=["h@x", "h@x"],
            player_count=2,
            seed=s,
            map_bin="column:3",
            action_family="center",
            features={},
            rewards={0: 1, 1: 0},
        )
        for s in range(10)
        for j in range(2)
    ]
    assert not _opening_observed_effects(rows)


def test_joint_reply_classes():
    spec = StrategyExperimentSpec("four_in_a_row", (2,), ("random",))
    replies = [a for a in StrategyRunner(spec)._opening_arms(2, 42) if a[1].startswith("response:")]
    assert len(replies) == 25
    from strategy.adapters.four_in_a_row import response_label

    assert {r[0] for r in replies} == {response_label(a, b) for a in range(7) for b in range(7)}
    assert response_label(0, 0) != response_label(0, 6) == response_label(6, 0)


def test_equal_instruments_not_equal_cells():
    ds = [
        dict(
            intervention=False,
            match_id=m + str(i) + str(j),
            player_id=i,
            phase="early",
            instruments=[m, m],
            player_count=2,
            seed=j,
            map_bin="X" if j == 1 else "Y",
            rewards={i: float((m == "a") == (j == 1)), 1 - i: float((m == "a") != (j == 1))},
        )
        for m, i in [("a", 0), ("a", 1), ("b", 0)]
        for j in (1, 2)
    ]
    row = _observed_maps(ds)[1][0]
    assert row["effect"] == 0 and row["heterogeneity_range"] == 1
    assert row["independent_blocks"] == 1 and row["baseline_blocks"] == 2


def test_unsupported_alternative_is_only_pooled():
    from strategy.service import _regret

    rows = [
        dict(action=i, model_avg_reward=v, avg_reward=p)
        for i, v, p in [(0, 0, 0), (4, 0, 0), (3, None, 0.5)]
    ]
    assert _regret(rows, 0, "model_avg_reward") == 0
    assert _regret(rows, 0, "avg_reward") == 0.5
    assert _regret(rows[1:], 4, "model_avg_reward") is None


def test_incomplete_bounds_are_not_exact_regret():
    g = make_game("four_in_a_row")
    a = AlphaBetaAgent(depth=3, exact_root_scores=False)
    action = a.select_action(g, g.initial_state())
    payload = _safe_search_stats(a.last_search_stats(), action)
    assert sum(s["bound"] == "upper" for s in payload["action_scores"]) == 6
    assert payload["estimated_regret"] is None
