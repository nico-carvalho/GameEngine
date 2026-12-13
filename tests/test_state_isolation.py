from random import Random

import pytest

from agents.heuristic_agent import HeuristicAgent
from agents.is_puct_agent import InformationSetPUCTAgent
from agents.mcts_agent import MCTSAgent
from algorithms.minimax.search import alphabeta_root_scores
from games.registry import make_game


@pytest.mark.parametrize("viewer", [0, 1])
def test_sampled_pools_ignore_warm_cache(viewer):
    game = make_game("schotten_totten", seed=2)
    s = game.initial_state()
    for seat in (viewer, 1 - viewer):
        s.public_unrevealed_pool(seat)
    w = game.sample_determinization(s, viewer, Random(11))
    assert w.hands[1 - viewer] != s.hands[1 - viewer]
    for seat in (0, 1):
        pool = w.public_unrevealed_pool(seat)
        assert set(pool) == set(w.deck.cards + w.hands[1 - seat])
        assert len(set(pool + w.hands[seat])) == 54
        cold = game.clone_state(w)
        cold._invalidate_public_pool_cache()
        assert w.public_unrevealed_key(seat) == cold.public_unrevealed_key(seat)
        assert w.public_unrevealed_mask(seat) == cold.public_unrevealed_mask(seat)


def test_scores_and_clones_own_returned_domains():
    game = make_game("kingdomino", seed=0)
    s = game.initial_state()
    scores = s.get_scores()
    clone = game.clone_state(s)
    for board in (s, clone):
        board.get_scores()[0]["domains"].append((1, 10, 10, 100))
        assert s.get_scores() == clone.get_scores() == scores


@pytest.mark.parametrize("puct", [True, False])
@pytest.mark.parametrize(
    "dims", [[(6, 7, 4), (4, 4, 4)], [(4, 4, 4), (6, 7, 4)], [(6, 7, 4), (6, 7, 5)]]
)
def test_reuse_respects_rules(dims, puct):
    agent = (
        InformationSetPUCTAgent(iterations=12, seed=0)
        if puct
        else MCTSAgent(iterations=12, reuse_tree=True, seed=0)
    )
    keys = []
    for rows, cols, connect in dims:
        g = make_game("four_in_a_row", rows=rows, cols=cols, connect=connect)
        s = g.initial_state()
        keys.append(g.tree_reuse_key(s))
        assert agent.select_action(g, s) in g.legal_actions(s)
        if puct:
            assert all(
                (p.state.rows, p.state.cols, p.state.connect) == (rows, cols, connect)
                for p in agent._particles
            )
    assert keys[0] != keys[1]


@pytest.mark.parametrize("context", [True, False])
def test_evaluator_failure_restores_state(monkeypatch, context):
    g = make_game("four_in_a_row")
    s = g.initial_state()
    before = g.clone_state(s)

    def fail(*args):
        raise RuntimeError("evaluation")

    if context:
        monkeypatch.setattr(g, "action_heuristic_context", lambda *args: 1)
        monkeypatch.setattr(g, "action_heuristic_from_context", fail)
    with pytest.raises(RuntimeError, match="evaluation"):
        HeuristicAgent(evaluator=None if context else fail).select_action(g, s)
    assert g.tree_reuse_key(s) == g.tree_reuse_key(before)
    assert g.legal_actions(s) == g.legal_actions(before)
    assert s.grid == before.grid


@pytest.mark.parametrize("mode", ["rules", "filtered"])
def test_maxn_equivalence_once(monkeypatch, mode):
    g = make_game("odin", 3, seed=18)
    s = g.initial_state()
    rng = Random(4)
    while g.is_chance_node(s):
        g.apply_action(s, g.sample_chance_action(s, rng))
    calls = []

    def record(state, pid, actions):
        calls.append(pid)
        return actions

    monkeypatch.setattr(g, "equivalent_search_actions", record)
    result = alphabeta_root_scores(g, s, 2, maxn_beam_width=0, action_policy_mode=mode)
    assert len(calls) == (0 if mode == "rules" else 1 + len(result.action_scores))


@pytest.mark.parametrize("leader_hand", [[(3, 0), (3, 1)], [(3, 0)]])
def test_odin_uniform_finish_only_for_entitled_leader(leader_hand):
    g = make_game("odin", 2, seed=8)
    s = g.initial_state()
    s.hands = [[(1, 0), (2, 1)], leader_hand]
    s.last_player = 0
    s._end_trick()
    assert s.current_player == 0 and s.scores == [0, 0]
    s.last_player = 1
    s.scores[0] = s.point_limit - 1
    s._end_trick()
    assert g.is_terminal(s) and s.round_winner == 1
    assert s.scores == [s.point_limit + 1, 0]


@pytest.mark.parametrize("key", ["solitaire", "solitaire_legacy"])
def test_fast_policy_subsets_and_order_survive_undo(key):
    from games.solitaire.game import (
        solitaire_pruned_search_actions,
        solitaire_rollout_priority_actions,
    )

    g = make_game(key, seed=61)
    s = g.initial_state()
    rng = Random(27)
    for _ in range(120):
        if g.is_terminal(s):
            break
        legal = g.legal_actions(s)
        pruned = solitaire_pruned_search_actions(s, 0, legal, game=g)
        fast = solitaire_rollout_priority_actions(s)
        assert set(fast) <= set(legal) and set(pruned) <= set(legal)
        action = rng.choice(legal)
        undo = g.apply_action(s, action)
        g.undo_action(s, undo)
        assert g.legal_actions(s) == legal
        assert fast == solitaire_rollout_priority_actions(s)
        assert pruned == solitaire_pruned_search_actions(s, 0, legal, game=g)
        g.apply_action(s, action)
