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
