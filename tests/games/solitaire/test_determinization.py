from __future__ import annotations

import random

from agents.base import Agent
from agents.determinization import wrap_if_imperfect
from games.solitaire.game import (
    SolitaireGame,
)
from games.solitaire.state import (
    SolitaireAction,
)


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


class _FixedActionAgent(Agent):
    def __init__(self, action):
        super().__init__(label="Fixed")
        self.action = action

    def select_action(self, game, state):
        return self.action


def test_determinization_forced_move_does_not_reuse_previous_search_stats():
    from agents.determinization import DeterminizationWrapper
    from agents.tree_search_agent import AlphaBetaAgent

    class ForcedGame(SolitaireGame):
        def legal_actions(self, state):
            return super().legal_actions(state)[:1]

    game = SolitaireGame(seed=1810)
    state = game.initial_state()
    agent = DeterminizationWrapper(AlphaBetaAgent(depth=1), num_worlds=1, seed=1)
    agent.select_action(game, state)
    assert agent.last_search_stats() is not None
    assert agent.select_action(ForcedGame(), state) in game.legal_actions(state)
    assert agent.last_search_stats() is None
