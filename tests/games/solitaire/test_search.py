from __future__ import annotations

import pytest

from agents.defaults import INTERACTIVE, create_agent
from agents.determinization import wrap_if_imperfect
from algorithms.mcts.search import MCTSNode, MCTSSearch
from algorithms.minimax.search import alphabeta_root_scores
from engine.action_policy import ActionPolicyMode
from games.solitaire.cards import Card
from games.solitaire.game import (
    SolitaireGame,
)
from games.solitaire.state import (
    SolitaireAction,
    TableauCard,
)
from tests.support.solitaire import _empty_state


@pytest.mark.slow
def test_framework_agents_return_legal_solitaire_actions():
    game = SolitaireGame(seed=9)
    state = game.initial_state()

    for key in ("random", "heuristic", "mcts", "alphabeta"):
        raw_agent = create_agent(key, game=game, profile=INTERACTIVE)
        agent = wrap_if_imperfect(raw_agent, game, num_worlds=2, seed=11)
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state)


def test_removed_solitaire_agent_aliases_are_rejected():
    game = SolitaireGame(seed=8)

    for key in ("random_rules", "heuristic_rules", "alphabeta_rules", "mcts_rules"):
        with pytest.raises(KeyError):
            create_agent(key, game=game)


def test_heuristic_rules_penalizes_repeated_stock_cycle_without_policy_pruning():
    game = SolitaireGame()
    state = _empty_state()
    state.waste = [Card("spades", 12)]
    state.tableau[0] = [TableauCard(Card("clubs", 8), True)]
    state.tableau[1] = [TableauCard(Card("hearts", 9), True)]
    state.tableau[2] = [TableauCard(Card("diamonds", 2), True)]
    state.tableau[3] = [TableauCard(Card("clubs", 3), True)]
    state.tableau[4] = [TableauCard(Card("hearts", 4), True)]
    state.tableau[5] = [TableauCard(Card("clubs", 5), True)]
    state.tableau[6] = [TableauCard(Card("diamonds", 6), True)]
    reset = SolitaireAction("RESET_STOCK")
    neutral = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )
    token = game.apply_action(state, reset)
    repeated_reset_key = state.public_position_key()
    game.undo_action(state, token)
    state.seen_public_positions[repeated_reset_key] = 1
    agent = create_agent("heuristic", game=game)

    action = agent.select_action(game, state)
    stats = agent.last_search_stats()

    assert reset in game.legal_actions(state)
    assert neutral in game.legal_actions(state)
    assert action == neutral
    assert stats is not None
    assert stats.extra["root_legal_count"] == len(game.legal_actions(state))
    assert stats.extra["root_filtered_count"] == len(game.legal_actions(state))


def test_alphabeta_rules_scores_full_legal_set_and_penalizes_repeated_stock_cycle():
    game = SolitaireGame()
    state = _empty_state()
    state.waste = [Card("spades", 12)]
    state.tableau[0] = [TableauCard(Card("clubs", 8), True)]
    state.tableau[1] = [TableauCard(Card("hearts", 9), True)]
    state.tableau[2] = [TableauCard(Card("diamonds", 2), True)]
    state.tableau[3] = [TableauCard(Card("clubs", 3), True)]
    state.tableau[4] = [TableauCard(Card("hearts", 4), True)]
    state.tableau[5] = [TableauCard(Card("clubs", 5), True)]
    state.tableau[6] = [TableauCard(Card("diamonds", 6), True)]
    reset = SolitaireAction("RESET_STOCK")
    neutral = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )
    token = game.apply_action(state, reset)
    repeated_reset_key = state.public_position_key()
    game.undo_action(state, token)
    state.seen_public_positions[repeated_reset_key] = 1

    result = alphabeta_root_scores(
        game,
        state,
        depth=2,
        use_transposition_table=True,
        action_policy_mode=ActionPolicyMode.RULES,
    )

    legal = game.legal_actions(state)
    assert reset in legal
    assert neutral in legal
    assert set(result.action_scores) == set(legal)
    assert result.metadata["root_legal_count"] == len(legal)
    assert result.metadata["root_filtered_count"] == len(legal)
    assert result.metadata["algo"] == "single_player"
    assert result.metadata["tt_stores"] > 0
    assert result.action_scores[neutral].value > result.action_scores[reset].value
    assert result.chosen_action != reset


def test_alphabeta_pruned_scores_legal_subset_only():
    game = SolitaireGame(rules_variant="legacy_any_rank")
    state = _empty_state()
    state.rules_variant = "legacy_any_rank"
    state.tableau[0] = [
        TableauCard(Card("spades", 13), True),
        TableauCard(Card("hearts", 12), True),
        TableauCard(Card("clubs", 11), True),
        TableauCard(Card("diamonds", 10), True),
        TableauCard(Card("spades", 9), True),
        TableauCard(Card("hearts", 8), True),
        TableauCard(Card("clubs", 7), True),
    ]
    legal = game.legal_actions(state)

    result = alphabeta_root_scores(
        game,
        state,
        depth=1,
        action_policy_mode=ActionPolicyMode.PRUNED,
    )

    assert result.metadata["action_policy_mode"] == ActionPolicyMode.PRUNED
    assert result.metadata["root_legal_count"] == len(legal)
    assert result.metadata["root_filtered_count"] < len(legal)
    assert set(result.action_scores).issubset(set(legal))
    assert result.chosen_action in legal


def test_mcts_root_selection_uses_visits_and_rewards_not_action_score():
    class NoActionScoreSolitaire(SolitaireGame):
        def action_heuristic(self, state, player_id, action, value_after_action):
            raise AssertionError("plain MCTS root selection must not use action scoring")

    game = NoActionScoreSolitaire()
    state = _empty_state()
    state.waste = [Card("spades", 12)]
    state.tableau[0] = [TableauCard(Card("clubs", 8), True)]
    state.tableau[1] = [TableauCard(Card("hearts", 9), True)]
    reset = SolitaireAction("RESET_STOCK")
    neutral = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )
    root = MCTSNode(parent=None, action=None, player_id=0, untried_actions=[])
    reset_child = MCTSNode(parent=root, action=reset, player_id=0, untried_actions=[])
    neutral_child = MCTSNode(parent=root, action=neutral, player_id=0, untried_actions=[])
    reset_child.visit_count = 3
    neutral_child.visit_count = 3
    reset_child.total_rewards = {0: 1.8}
    neutral_child.total_rewards = {0: 1.5}
    root.children = [reset_child, neutral_child]

    search = MCTSSearch(iterations=1, action_policy_mode=ActionPolicyMode.RULES)

    assert search._best_child_action(game, state, root, 0) == reset


def test_plain_mcts_remains_uct_and_does_not_use_solitaire_policy_priors():
    class NoPriorsSolitaire(SolitaireGame):
        def policy_priors(self, state, player_id, actions):
            raise AssertionError("plain MCTS must not consume policy priors")

    game = NoPriorsSolitaire(seed=8)
    state = game.initial_state()
    search = MCTSSearch(iterations=2, action_policy_mode=ActionPolicyMode.RULES)

    result = search.search_result(game, state)

    assert result.chosen_action in game.legal_actions(state)
    assert result.metadata["selector_mode"] == "mcts"


def test_solitaire_alpha_injected_deadline_fallback_restores_full_history(monkeypatch):
    import json

    from agents.tree_search_agent import AlphaBetaAgent
    from algorithms.minimax.search import _SearchControl, _SearchTimeout
    from experiments.search_benchmarking import serializable_search_stats
    from experiments.solitaire_diagnostics import state_payload

    game = SolitaireGame(seed=1810)
    state = game.initial_state()
    before = state_payload(state)

    def expire(control):
        control.timed_out = True
        raise _SearchTimeout

    monkeypatch.setattr(_SearchControl, "check_deadline", expire)
    agent = AlphaBetaAgent(depth=2, time_limit_sec=0.01)
    action = agent.select_action(game, state)
    assert action in game.legal_actions(state)
    assert state_payload(state) == before
    stats = serializable_search_stats(agent)
    assert stats["extra"]["timed_out"]
    assert stats["extra"]["completed_depth"] == 0
    json.dumps(stats, allow_nan=False)
