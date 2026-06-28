"""Regression tests for Klondike solitaire."""

from __future__ import annotations

import json
import random

import pytest

from agents.base import Agent
from agents.defaults import INTERACTIVE, create_agent
from agents.determinization import wrap_if_imperfect
from algorithms.mcts.search import MCTSNode, MCTSSearch
from algorithms.minimax.search import alphabeta_root_scores
from engine.action_policy import ActionPolicyMode, select_actions
from games.solitaire.cards import SUITS, Card
from games.solitaire.game import SolitaireGame, solitaire_action_priority
from games.solitaire.rollout import heuristic_rollout_policy
from games.solitaire.state import (
    NUM_TABLEAU_COLUMNS,
    POSITION_REPEAT_LOSS_THRESHOLD,
    SolitaireAction,
    SolitaireState,
    TableauCard,
)
from interface.adapters.solitaire_view import SolitaireView


def _empty_state() -> SolitaireState:
    return SolitaireState(
        tableau=[[] for _ in range(NUM_TABLEAU_COLUMNS)],
        stock=[],
        waste=[],
        foundations={suit: [] for suit in SUITS},
    )


def test_pruned_action_policy_dedupes_and_reports_metadata():
    class DedupeSearchSolitaire(SolitaireGame):
        def search_actions(self, state, player_id, actions):
            return [actions[-1], actions[-1]]

    game = DedupeSearchSolitaire()
    state = _empty_state()
    state.stock = [Card("spades", 9)]
    state.tableau[0] = [TableauCard(Card("clubs", 1), True)]
    legal = game.legal_actions(state)

    selection = select_actions(game, state, mode=ActionPolicyMode.PRUNED)

    assert selection.full_actions == legal
    assert selection.actions == [legal[-1]]
    assert selection.metadata["action_policy_mode"] == ActionPolicyMode.PRUNED
    assert selection.metadata["root_legal_count"] == len(legal)
    assert selection.metadata["root_filtered_count"] == 1
    assert selection.metadata["root_filter_applied"] is True
    assert selection.metadata["root_filter_fallback"] is False


def test_pruned_action_policy_falls_back_when_empty():
    class EmptySearchSolitaire(SolitaireGame):
        def search_actions(self, state, player_id, actions):
            return []

    game = EmptySearchSolitaire()
    state = _empty_state()
    state.stock = [Card("spades", 9)]

    selection = select_actions(game, state, mode=ActionPolicyMode.PRUNED)

    assert selection.actions == game.legal_actions(state)
    assert selection.metadata["root_filter_applied"] is False
    assert selection.metadata["root_filter_fallback"] is True


def test_pruned_action_policy_rejects_illegal_search_action():
    class IllegalSearchSolitaire(SolitaireGame):
        def search_actions(self, state, player_id, actions):
            return [SolitaireAction("RESET_STOCK")]

    game = IllegalSearchSolitaire()
    state = _empty_state()
    state.stock = [Card("spades", 9)]

    with pytest.raises(ValueError, match="search_actions returned illegal"):
        select_actions(game, state, mode=ActionPolicyMode.PRUNED)


def test_initial_deal_is_seeded_and_has_klondike_shape():
    game_a = SolitaireGame(seed=123)
    game_b = SolitaireGame(seed=123)
    game_c = SolitaireGame(seed=124)

    state_a = game_a.initial_state()
    state_b = game_b.initial_state()
    state_c = game_c.initial_state()

    assert state_a.to_tuple() == state_b.to_tuple()
    assert state_a.to_tuple() != state_c.to_tuple()
    assert [len(col) for col in state_a.tableau] == [1, 2, 3, 4, 5, 6, 7]
    assert len(state_a.stock) == 24

    seen = set()
    for col_idx, col in enumerate(state_a.tableau):
        assert [entry.face_up for entry in col] == [False] * col_idx + [True]
        seen.update(entry.card.id for entry in col)
    seen.update(card.id for card in state_a.stock)
    assert len(seen) == 52


def test_draw_stock_moves_three_cards_to_waste_and_undo_restores_state():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("clubs", 1), Card("diamonds", 2), Card("spades", 3)]
    before = state.to_tuple()

    token = game.apply_action(state, SolitaireAction("DRAW_STOCK"))

    assert state.stock == []
    assert [card.label for card in state.waste] == ["3S", "2D", "AC"]
    game.undo_action(state, token)
    assert state.to_tuple() == before


def test_reset_stock_recycles_waste_without_shuffle():
    game = SolitaireGame()
    state = _empty_state()
    state.waste = [Card("clubs", 1), Card("diamonds", 2), Card("spades", 3)]

    action = SolitaireAction("RESET_STOCK")
    assert action in game.legal_actions(state)
    game.apply_action(state, action)

    assert state.waste == []
    assert [card.label for card in state.stock] == ["3S", "2D", "AC"]
    assert state.stock[-1].label == "AC"
    assert state.stock_order_known is True


def test_repeated_position_ends_as_loss_after_threshold():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("clubs", 1)]
    state.record_current_position()

    for _ in range(POSITION_REPEAT_LOSS_THRESHOLD - 1):
        game.apply_action(state, SolitaireAction("DRAW_STOCK"))
        assert not game.is_terminal(state)
        game.apply_action(state, SolitaireAction("RESET_STOCK"))
        assert not game.is_terminal(state)

    game.apply_action(state, SolitaireAction("DRAW_STOCK"))
    assert not game.is_terminal(state)
    game.apply_action(state, SolitaireAction("RESET_STOCK"))
    assert game.is_terminal(state)
    assert state.lost_reason == "repeated_position"
    assert game.rewards(state) == {0: 0.0}


def test_pimc_wrapper_keeps_full_solitaire_root_legal_set():
    game = SolitaireGame(seed=8)
    state = game.initial_state()
    repeated_action = game.legal_actions(state)[0]

    token = game.apply_action(state, repeated_action)
    repeated_key = state.position_key()
    game.undo_action(state, token)
    state.seen_positions[repeated_key] = 1

    wrapped = wrap_if_imperfect(
        _FixedActionAgent(repeated_action),
        game,
        num_worlds=2,
        seed=4,
    )

    assert wrapped.select_action(game, state) == repeated_action


def test_action_heuristic_prefers_hidden_reveal_over_neutral_tableau_shuffle():
    game = SolitaireGame()
    state = _empty_state()
    state.tableau[0] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("spades", 4), True),
    ]
    state.tableau[1] = [TableauCard(Card("hearts", 5), True)]
    state.tableau[2] = [TableauCard(Card("clubs", 8), True)]
    state.tableau[3] = [TableauCard(Card("hearts", 9), True)]
    reveal = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )
    neutral = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=2,
        target_col=3,
        count=1,
    )

    actions = game.legal_actions(state)

    assert reveal in actions
    assert neutral in actions
    assert game.action_heuristic(state, 0, reveal, 0.0) > game.action_heuristic(
        state,
        0,
        neutral,
        0.0,
    )


def test_rollout_uses_shared_solitaire_action_priority():
    game = SolitaireGame()
    state = _empty_state()
    state.tableau[0] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("spades", 4), True),
    ]
    state.tableau[1] = [TableauCard(Card("hearts", 5), True)]
    state.tableau[2] = [TableauCard(Card("clubs", 8), True)]
    state.tableau[3] = [TableauCard(Card("hearts", 9), True)]
    reveal = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )
    neutral = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=2,
        target_col=3,
        count=1,
    )

    assert reveal in game.legal_actions(state)
    assert neutral in game.legal_actions(state)
    assert solitaire_action_priority(state, reveal) > solitaire_action_priority(state, neutral)
    best_priority = max(
        solitaire_action_priority(state, action)
        for action in game.legal_actions(state)
    )
    for seed in range(5):
        action = heuristic_rollout_policy(game, state, random.Random(seed))
        assert solitaire_action_priority(state, action) == best_priority


def test_pruned_solitaire_search_prioritizes_foundation_before_reveal_moves():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("spades", 9)]
    state.tableau[0] = [TableauCard(Card("clubs", 1), True)]
    state.tableau[1] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("spades", 4), True),
    ]
    state.tableau[2] = [TableauCard(Card("hearts", 5), True)]
    foundation = SolitaireAction("TABLEAU_TO_FOUNDATION", source_col=0)
    reveal = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=1,
        target_col=2,
        count=1,
    )

    legal = game.legal_actions(state)
    pruned = select_actions(game, state, mode=ActionPolicyMode.PRUNED).actions

    assert foundation in legal
    assert reveal in legal
    assert foundation in pruned
    assert reveal not in pruned
    assert SolitaireAction("DRAW_STOCK") not in pruned
    assert set(pruned).issubset(set(legal))


def test_pruned_solitaire_search_preserves_reveal_when_no_foundation_move_exists():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("spades", 9)]
    state.tableau[0] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("spades", 4), True),
    ]
    state.tableau[1] = [TableauCard(Card("hearts", 5), True)]
    state.tableau[2] = [TableauCard(Card("clubs", 8), True)]
    state.tableau[3] = [TableauCard(Card("hearts", 9), True)]
    reveal = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )

    legal = game.legal_actions(state)
    pruned = select_actions(game, state, mode=ActionPolicyMode.PRUNED).actions

    assert reveal in legal
    assert reveal in pruned
    assert SolitaireAction("DRAW_STOCK") not in pruned
    assert set(pruned).issubset(set(legal))


def test_pruned_solitaire_search_caps_neutral_tableau_suffixes():
    game = SolitaireGame()
    state = _empty_state()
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
    pruned = select_actions(game, state, mode=ActionPolicyMode.PRUNED).actions
    neutral = [
        action
        for action in pruned
        if action.kind == "TABLEAU_TO_TABLEAU"
        and not game._tableau_move_reveals_hidden(state, action)
        and not game._tableau_move_creates_empty_column(state, action)
    ]
    neutral_pairs = {(action.source_col, action.target_col) for action in neutral}

    assert len(legal) > len(pruned)
    assert len(neutral) <= 6
    assert len(neutral_pairs) == len(neutral)
    assert all(action.count == 1 for action in neutral)
    assert set(pruned).issubset(set(legal))


def test_pruned_solitaire_search_gates_foundation_to_tableau_moves():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("spades", 9)]
    state.foundations["clubs"] = [Card("clubs", 1), Card("clubs", 2)]
    state.tableau[0] = [TableauCard(Card("hearts", 3), True)]
    useless = SolitaireAction(
        "FOUNDATION_TO_TABLEAU",
        source_col=SUITS.index("clubs"),
        target_col=0,
    )

    legal = game.legal_actions(state)
    pruned = select_actions(game, state, mode=ActionPolicyMode.PRUNED).actions

    assert useless in legal
    assert useless not in pruned
    assert SolitaireAction("DRAW_STOCK") in pruned


def test_pruned_solitaire_search_keeps_foundation_to_tableau_when_it_unlocks_reveal():
    game = SolitaireGame()
    state = _empty_state()
    state.foundations["spades"] = [
        Card("spades", 1),
        Card("spades", 2),
        Card("spades", 3),
        Card("spades", 4),
    ]
    state.tableau[0] = [TableauCard(Card("hearts", 5), True)]
    state.tableau[1] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("hearts", 3), True),
    ]
    for col_idx in range(2, NUM_TABLEAU_COLUMNS):
        state.tableau[col_idx] = [TableauCard(Card("hearts", 9), True)]
    useful = SolitaireAction(
        "FOUNDATION_TO_TABLEAU",
        source_col=SUITS.index("spades"),
        target_col=0,
    )

    legal = game.legal_actions(state)
    pruned = select_actions(game, state, mode=ActionPolicyMode.PRUNED).actions

    assert useful in legal
    assert useful in pruned
    assert set(pruned).issubset(set(legal))


def test_pruned_solitaire_search_is_non_empty_legal_subset():
    game = SolitaireGame(seed=8)
    state = game.initial_state()
    legal = game.legal_actions(state)

    selection = select_actions(game, state, mode=ActionPolicyMode.PRUNED)

    assert selection.actions
    assert set(selection.actions).issubset(set(legal))
    assert selection.metadata["root_filtered_count"] <= selection.metadata["root_legal_count"]


def test_action_heuristic_rewards_tableau_setup_that_unlocks_foundation():
    game = SolitaireGame()
    state = _empty_state()
    state.foundations["hearts"] = [Card("hearts", 1), Card("hearts", 2)]
    state.tableau[0] = [
        TableauCard(Card("hearts", 3), True),
        TableauCard(Card("clubs", 2), True),
    ]
    state.tableau[1] = [TableauCard(Card("diamonds", 3), True)]
    setup = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )

    actions = game.legal_actions(state)

    assert setup in actions
    assert game.action_heuristic(state, 0, setup, 0.0) > 0.0


def test_foundation_to_tableau_inverse_is_scored_below_stock_flow():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("spades", 9)]
    state.foundations["clubs"] = [Card("clubs", 1), Card("clubs", 2)]
    state.tableau[0] = [TableauCard(Card("hearts", 3), True)]
    draw = SolitaireAction("DRAW_STOCK")
    foundation_to_tableau = SolitaireAction(
        "FOUNDATION_TO_TABLEAU",
        source_col=SUITS.index("clubs"),
        target_col=0,
    )

    actions = game.legal_actions(state)

    assert draw in actions
    assert foundation_to_tableau in actions
    assert game.action_heuristic(state, 0, draw, 0.0) > game.action_heuristic(
        state,
        0,
        foundation_to_tableau,
        0.0,
    )


def test_max_turn_guard_ends_as_loss():
    game = SolitaireGame()
    state = _empty_state()
    state.stock = [Card("clubs", 1)]
    state.turn = game.max_game_length - 1

    game.apply_action(state, SolitaireAction("DRAW_STOCK"))

    assert game.is_terminal(state)
    assert state.lost_reason == "max_turns_exceeded"
    assert game.rewards(state) == {0: 0.0}


def test_foundations_start_with_aces_and_build_by_suit():
    game = SolitaireGame()
    state = _empty_state()
    state.waste = [Card("hearts", 1)]

    ace_action = SolitaireAction("WASTE_TO_FOUNDATION")
    assert ace_action in game.legal_actions(state)
    game.apply_action(state, ace_action)
    assert [card.label for card in state.foundations["hearts"]] == ["AH"]

    state.waste = [Card("hearts", 2)]
    assert ace_action in game.legal_actions(state)
    game.apply_action(state, ace_action)
    assert [card.label for card in state.foundations["hearts"]] == ["AH", "2H"]


def test_tableau_requires_descending_alternating_colors():
    game = SolitaireGame()
    state = _empty_state()
    state.tableau[0] = [TableauCard(Card("clubs", 7), True)]
    state.waste = [Card("hearts", 6)]

    red_six = SolitaireAction("WASTE_TO_TABLEAU", target_col=0)
    assert red_six in game.legal_actions(state)

    state.waste = [Card("spades", 6)]
    assert red_six not in game.legal_actions(state)


def test_empty_tableau_column_accepts_any_visible_card_or_sequence():
    game = SolitaireGame()
    state = _empty_state()
    state.waste = [Card("clubs", 12)]

    assert SolitaireAction("WASTE_TO_TABLEAU", target_col=0) in game.legal_actions(state)

    state.waste = []
    state.tableau[1] = [
        TableauCard(Card("hearts", 12), True),
        TableauCard(Card("clubs", 11), True),
    ]
    assert SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=1,
        target_col=0,
        count=2,
    ) in game.legal_actions(state)


def test_tableau_generation_keeps_middle_sequence_starts_for_empty_columns():
    game = SolitaireGame()
    state = _empty_state()
    state.tableau[0] = [
        TableauCard(Card("spades", 13), True),
        TableauCard(Card("hearts", 12), True),
        TableauCard(Card("clubs", 11), True),
        TableauCard(Card("diamonds", 10), True),
        TableauCard(Card("spades", 9), True),
        TableauCard(Card("hearts", 8), True),
        TableauCard(Card("clubs", 7), True),
    ]

    actions = set(game.legal_actions(state))

    assert SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=7,
    ) in actions
    assert SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=4,
    ) in actions
    assert SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    ) in actions


def test_foundation_to_tableau_is_legal_when_tableau_rule_matches():
    game = SolitaireGame()
    state = _empty_state()
    state.foundations["clubs"] = [Card("clubs", 1), Card("clubs", 2)]
    state.tableau[0] = [TableauCard(Card("hearts", 3), True)]
    action = SolitaireAction(
        "FOUNDATION_TO_TABLEAU",
        source_col=SUITS.index("clubs"),
        target_col=0,
    )

    assert action in game.legal_actions(state)
    game.apply_action(state, action)

    assert state.foundations["clubs"] == [Card("clubs", 1)]
    assert state.tableau[0][-1] == TableauCard(Card("clubs", 2), True)


def test_tableau_move_can_reveal_hidden_top_card():
    game = SolitaireGame()
    state = _empty_state()
    state.tableau[0] = [
        TableauCard(Card("diamonds", 9), False),
        TableauCard(Card("spades", 4), True),
    ]
    state.tableau[1] = [TableauCard(Card("hearts", 5), True)]
    action = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=1,
        count=1,
    )

    assert action in game.legal_actions(state)
    game.apply_action(state, action)

    assert state.tableau[0][-1].card == Card("diamonds", 9)
    assert state.tableau[0][-1].face_up is True
    assert [entry.card for entry in state.tableau[1]] == [
        Card("hearts", 5),
        Card("spades", 4),
    ]


def test_action_encoding_roundtrips_legal_actions():
    game = SolitaireGame(seed=5)
    state = game.initial_state()

    for action in game.legal_actions(state):
        action_int = game.action_to_int(state, action)
        assert 0 <= action_int < game.num_distinct_actions
        assert game.int_to_action(state, action_int) == action

    mask = game.legal_actions_mask(state)
    assert sum(mask) == len(game.legal_actions(state))


def test_determinization_preserves_public_observation_and_legal_actions():
    game = SolitaireGame(seed=42)
    state = game.initial_state()
    game.apply_action(state, SolitaireAction("DRAW_STOCK"))
    observation = game.observation(state, 0)
    tensor = game.observation_tensor(state, 0)
    legal = set(game.legal_actions(state))

    world = game.sample_determinization(state, 0, random.Random(7))

    assert game.observation(world, 0) == observation
    assert game.observation_tensor(world, 0) == tensor
    assert set(game.legal_actions(world)) == legal
    assert len(world.stock) == len(state.stock)
    assert world.to_tuple() != state.to_tuple()


def test_determinization_preserves_public_repeat_history_for_action_scoring():
    game = SolitaireGame(seed=2)
    state = game.initial_state()
    actions = game.legal_actions(state)
    assert len(actions) > 1
    repeated_action = SolitaireAction(
        "TABLEAU_TO_TABLEAU",
        source_col=0,
        target_col=5,
        count=1,
    )
    assert repeated_action in actions

    token = game.apply_action(state, repeated_action)
    repeated_public_key = state.public_position_key()
    game.undo_action(state, token)
    state.seen_public_positions[repeated_public_key] = 1

    world = game.sample_determinization(state, 0, random.Random(7))
    repeated_score = game.action_heuristic(world, 0, repeated_action, 0.0)

    assert world.seen_public_positions[repeated_public_key] == 1
    assert repeated_score < 0.0


def test_solitaire_state_key_includes_repeat_history():
    game = SolitaireGame(seed=2)
    state = game.initial_state()
    clone = state.copy()

    clone.seen_public_positions[clone.public_position_key()] = 4

    assert game.state_key(clone) != game.state_key(state)


def test_solitaire_cached_keys_restore_after_apply_undo():
    game = SolitaireGame(seed=8)
    state = game.initial_state()
    before = game.state_key(state)
    action = game.legal_actions(state)[0]

    token = game.apply_action(state, action)
    assert game.state_key(state) != before

    game.undo_action(state, token)
    assert game.state_key(state) == before


def test_solitaire_no_undo_apply_matches_normal_transition():
    game = SolitaireGame(seed=8)
    state_a = game.initial_state()
    state_b = game.initial_state()
    action = game.legal_actions(state_a)[0]

    game.apply_action(state_a, action)
    game.apply_action_no_undo(state_b, action)

    assert state_b.to_tuple() == state_a.to_tuple()
    assert state_b.seen_positions == state_a.seen_positions
    assert state_b.seen_public_positions == state_a.seen_public_positions


def test_determinization_preserves_known_recycled_stock_order():
    game = SolitaireGame(seed=12)
    state = game.initial_state()
    while state.stock:
        game.apply_action(state, SolitaireAction("DRAW_STOCK"))
    game.apply_action(state, SolitaireAction("RESET_STOCK"))
    stock_labels = [card.label for card in state.stock]
    observation = game.observation(state, 0)
    tensor = game.observation_tensor(state, 0)

    world = game.sample_determinization(state, 0, random.Random(7))

    assert world.stock_order_known is True
    assert [card.label for card in world.stock] == stock_labels
    assert game.observation(world, 0) == observation
    assert game.observation_tensor(world, 0) == tensor


def test_framework_agents_return_legal_solitaire_actions():
    game = SolitaireGame(seed=9)
    state = game.initial_state()

    for key in ("random", "heuristic", "mcts", "alphabeta"):
        raw_agent = create_agent(key, game=game, profile=INTERACTIVE)
        agent = wrap_if_imperfect(raw_agent, game, num_worlds=2, seed=11)
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state)


def test_solitaire_agent_aliases_are_rules_only():
    game = SolitaireGame(seed=8)

    random_rules = create_agent("random_rules", game=game)
    heuristic_rules = create_agent("heuristic_rules", game=game)
    alphabeta_rules = create_agent("alphabeta_rules", game=game)
    mcts_rules = create_agent("mcts_rules", game=game)

    assert random_rules.action_policy_mode == ActionPolicyMode.RULES
    assert heuristic_rules.action_policy_mode == ActionPolicyMode.RULES
    assert alphabeta_rules.action_policy_mode == ActionPolicyMode.RULES
    assert mcts_rules.action_policy_mode == ActionPolicyMode.RULES
    assert mcts_rules.search.use_game_rollout_policy is False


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
    agent = create_agent("heuristic_rules", game=game)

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
    game = SolitaireGame()
    state = _empty_state()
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


def test_solitaire_view_adapter_roundtrip_and_hides_hidden_cards():
    game = SolitaireGame(seed=3)
    state = game.initial_state()
    adapter = SolitaireView()

    data = adapter.render_data(game, state, viewer_pid=0)
    json.dumps(data)
    assert data["type"] == "solitaire"
    assert data["stock_size"] == 24
    hidden_entries = [entry for col in data["tableau"] for entry in col if not entry["face_up"]]
    assert hidden_entries
    assert all(entry["card"] is None for entry in hidden_entries)

    payload = adapter.legal_actions_payload(game, state)
    decoded = {adapter.encode_action(state, entry["raw"]) for entry in payload}
    assert decoded == set(game.legal_actions(state))


def test_solitaire_build_session_smoke():
    from interface.game_session import build_session

    session = build_session("solitaire", ["human"], seed=17)
    payload = session.full_state_message()

    json.dumps(payload)
    assert payload["game"] == "solitaire"
    assert payload["num_players"] == 1
    assert payload["render_data"]["stock_size"] == 24


def test_solitaire_ui_uses_rules_alphabeta_and_mcts():
    from agents.determinization import DeterminizationWrapper
    from interface.game_session import build_session

    alphabeta_session = build_session("solitaire", ["alphabeta"], seed=8)
    mcts_session = build_session("solitaire", ["mcts"], seed=8)

    alphabeta_agent = alphabeta_session.agents[0]
    mcts_agent = mcts_session.agents[0]

    assert isinstance(alphabeta_agent, DeterminizationWrapper)
    assert isinstance(mcts_agent, DeterminizationWrapper)
    assert alphabeta_agent.num_worlds == 4
    assert mcts_agent.num_worlds == 4
    assert alphabeta_agent.action_policy_mode == ActionPolicyMode.RULES
    assert alphabeta_agent.inner.action_policy_mode == ActionPolicyMode.RULES
    assert alphabeta_agent.inner.depth == 2
    assert mcts_agent.action_policy_mode == ActionPolicyMode.RULES
    assert mcts_agent.inner.action_policy_mode == ActionPolicyMode.RULES
    assert mcts_agent.inner.search.action_policy_mode == ActionPolicyMode.RULES
    assert mcts_agent.inner.search.rollout_action_policy_mode == ActionPolicyMode.RULES
    assert mcts_agent.inner.search.use_game_rollout_policy is False


def test_solitaire_ga_candidate_matches_ui_heuristic_action_policy():
    from cli.tune_heuristic import _make_weighted_agent
    from games.solitaire.evaluation import DEFAULT_WEIGHTS

    game = SolitaireGame(seed=8)
    ui_heuristic = create_agent("heuristic", game=game, profile=INTERACTIVE)
    ga_candidate = _make_weighted_agent(game, DEFAULT_WEIGHTS)

    assert ui_heuristic.action_policy_mode == ActionPolicyMode.GUARDED
    assert ga_candidate.action_policy_mode == ui_heuristic.action_policy_mode


class _FixedActionAgent(Agent):
    def __init__(self, action):
        super().__init__(label="Fixed")
        self.action = action

    def select_action(self, game, state):
        return self.action
