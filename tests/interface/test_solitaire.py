from __future__ import annotations

import json

from engine.action_policy import ActionPolicyMode
from games.solitaire.game import (
    SolitaireGame,
)
from interface.adapters.solitaire_view import SolitaireView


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


def test_solitaire_ui_alphabeta_has_budget_and_keeps_hidden_sampling():
    from agents.determinization import DeterminizationWrapper
    from interface.game_session import build_session

    session = build_session("solitaire", ["alphabeta"], seed=1810)
    agent = session.agents[0]
    assert isinstance(agent, DeterminizationWrapper)
    assert agent.num_worlds == 4
    assert agent.inner.time_limit_sec == 0.025
    assert agent.inner.iterative_deepening
