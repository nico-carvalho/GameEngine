import random

from games.odin.game import OdinGame
from games.odin.policy import pruned_search_actions
from games.odin.state import Phase


def _policy_action(game, state, seed=1):
    policy = game.default_rollout_policy()
    assert policy is not None
    return policy(game, state, random.Random(seed))


def test_odin_rollout_policy_keeps_card_that_improves_uniformity():
    game = OdinGame(seed=1)
    state = game.initial_state()
    state.phase = Phase.KEEP
    state.current_player = 0
    state.hands[0] = [(5, 0), (5, 1)]
    state.pending_old_cards = [(5, 2), (9, 3)]

    action = _policy_action(game, state)

    assert action == ("KEEP", (5, 2))
    assert action in game.legal_actions_rollout(state)


def test_odin_rollout_policy_sheds_low_single_card_on_empty_table():
    game = OdinGame(seed=1)
    state = game.initial_state()
    state.phase = Phase.PLAY_OR_PASS
    state.current_player = 0
    state.table = []
    state.table_value = 0
    state.hands[0] = [(2, 0), (8, 1), (9, 2)]

    action = _policy_action(game, state)

    assert action == ("PLAY", ((2, 0),))
    assert action in game.legal_actions_rollout(state)


def test_odin_rollout_policy_prefers_play_that_leaves_uniform_hand():
    game = OdinGame(seed=1)
    state = game.initial_state()
    state.phase = Phase.PLAY_OR_PASS
    state.current_player = 0
    state.table = []
    state.table_value = 0
    state.hands[0] = [(2, 0), (5, 1), (5, 2), (5, 3)]

    action = _policy_action(game, state)

    assert action == ("PLAY", ((2, 0),))
    assert action in game.legal_actions_rollout(state)


def test_odin_rollout_policy_plays_over_pass_when_play_is_clean():
    game = OdinGame(seed=1)
    state = game.initial_state()
    state.phase = Phase.PLAY_OR_PASS
    state.current_player = 0
    state.table = [(4, 0)]
    state.table_value = 4
    state.hands[0] = [(5, 1), (8, 1), (9, 1)]

    action = _policy_action(game, state)

    assert action[0] == "PLAY"
    assert action in game.legal_actions_rollout(state)


def test_odin_rollout_policy_returns_only_rollout_legal_actions():
    game = OdinGame(seed=2)
    state = game.initial_state()

    action = _policy_action(game, state)

    assert action in game.legal_actions_rollout(state)


def test_odin_policy_priors_prefer_low_opening_shed():
    game = OdinGame(seed=1)
    state = game.initial_state()
    state.phase = Phase.PLAY_OR_PASS
    state.current_player = 0
    state.table = []
    state.table_value = 0
    state.hands[0] = [(2, 0), (8, 1), (9, 2)]
    actions = game.legal_actions_rollout(state)

    priors = game.policy_priors(state, 0, actions)

    assert priors[("PLAY", ((2, 0),))] > priors[("PLAY", ((9, 2),))]


def test_odin_policy_priors_prefer_play_that_leaves_uniform_hand():
    game = OdinGame(seed=1)
    state = game.initial_state()
    state.phase = Phase.PLAY_OR_PASS
    state.current_player = 0
    state.table = []
    state.table_value = 0
    state.hands[0] = [(2, 0), (5, 1), (5, 2), (5, 3)]
    actions = game.legal_actions_rollout(state)

    priors = game.policy_priors(state, 0, actions)

    assert priors[("PLAY", ((2, 0),))] > priors[("PLAY", ((5, 1),))]


def test_odin_pruned_search_actions_are_legal_and_limited():
    game = OdinGame(seed=1)
    state = game.initial_state()
    state.phase = Phase.PLAY_OR_PASS
    state.current_player = 0
    state.table = []
    state.table_value = 0
    state.hands[0] = [(2, 0), (4, 0), (6, 0), (5, 1), (5, 2), (5, 3)]
    legal = game.legal_actions(state)

    pruned = pruned_search_actions(state, 0, legal, max_actions=4)

    assert 1 <= len(pruned) <= 4
    assert set(pruned).issubset(set(legal))


def test_odin_pruned_search_actions_ignore_opponent_hidden_hand():
    game = OdinGame(seed=1)
    state = game.initial_state()
    state.phase = Phase.PLAY_OR_PASS
    state.current_player = 0
    state.table = [(4, 0)]
    state.table_value = 4
    state.hands[0] = [(5, 1), (8, 1), (9, 1), (6, 2), (7, 2)]
    legal = game.legal_actions(state)

    first = pruned_search_actions(state, 0, legal, max_actions=5)
    state.hands[1] = [(1, 0), (1, 1), (1, 2), (9, 3), (9, 4)]
    second = pruned_search_actions(state, 0, legal, max_actions=5)

    assert second == first


def _combination_response_state(num_players=2, point_limit=15):
    game = OdinGame(num_players=num_players, point_limit=point_limit, seed=42)
    state = game.initial_state()
    state.current_player = 0
    state.phase = Phase.PLAY_OR_PASS
    state.hands[0] = [(1, 1), (4, 1)]
    state.table = [(2, 0), (3, 0)]
    state.table_value = 32
    state.last_player = 1
    state.consecutive_passes = 0
    return game, state


def test_rollout_contests_multi_card_table_with_round_winning_combination():
    game, state = _combination_response_state()
    before = repr(state._snapshot())
    assert game.legal_actions_rollout(state) == [("PLAY", ((1, 1), (4, 1))), ("PASS",)]
    assert _policy_action(game, state) == ("PLAY", ((1, 1), (4, 1)))
    assert repr(state._snapshot()) == before


def test_combination_rollout_policy_uses_only_own_hand_and_public_table():
    game, state = _combination_response_state()
    first = _policy_action(game, state)
    state.hands[1] = [(5, 2), (6, 3)]
    assert _policy_action(game, state) == first


def test_rollout_keeps_forced_pass_when_no_combination_beats_table():
    game, state = _combination_response_state()
    state.hands[0] = [(1, 1), (2, 1)]
    assert game.legal_actions_rollout(state) == [("PASS",)]
    assert _policy_action(game, state) == ("PASS",)


def test_actual_rollout_can_finish_round_with_combination():
    from algorithms.mcts.rollout import RolloutConfig, rollout

    game, state = _combination_response_state(point_limit=1)
    config = RolloutConfig(
        rng=random.Random(1), rollout_policy=None, max_rollout_depth=20, rollout_truncation_depth=8
    )
    assert rollout(game, state, config) == {0: 1.0, 1: 0.0}
    assert state.phase == Phase.GAME_OVER
    assert state.scores[0] == 0


def test_explicit_rollout_value_function_overrides_game_search_value():
    from algorithms.mcts.rollout import RolloutConfig, rollout

    game, state = _combination_response_state()
    values = {0: 0.2, 1: 0.8}
    config = RolloutConfig(
        rng=random.Random(1),
        rollout_policy=None,
        max_rollout_depth=20,
        rollout_truncation_depth=0,
        value_fn=lambda g, s: values,
    )
    assert rollout(game, state, config) == values
