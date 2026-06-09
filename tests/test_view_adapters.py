"""
Tests for the web UI view adapters.

Each adapter is exercised for:

1. ``render_data`` returns a JSON-serialisable dict with the expected
   top-level keys and censored hidden information.
2. ``legal_actions_payload`` enumerates every legal action.
3. ``encode_action`` is the inverse of ``legal_actions_payload`` —
   decoding every ``raw`` dict yields the underlying action.
4. ``action_schema`` returns a sensible schema type.
5. ``describe_action`` produces a non-empty string for all legal
   actions (used for move history labels).
"""

from __future__ import annotations

import json

import pytest

from games.four_in_a_row.game import FourInARowGame
from games.kingdomino.game import KingdominoGame
from games.odin.game import OdinGame
from games.schotten_totten.game import SchottenTottenGame
from interface.adapters.four_in_a_row_view import FourInARowView
from interface.adapters.kingdomino_view import KingdominoView
from interface.adapters.odin_view import OdinView
from interface.adapters.schotten_totten_view import SchottenTottenView


def _roll_state_until(game, state, max_steps: int, predicate) -> None:
    """Advance a game until ``predicate(state)`` is True or max_steps reached."""
    import random

    rng = random.Random(123)
    for _ in range(max_steps):
        if predicate(state) or game.is_terminal(state):
            return
        if game.is_chance_node(state):
            outcomes = game.chance_outcomes(state)
            actions = [a for a, _ in outcomes]
            probs = [p for _, p in outcomes]
            pick = rng.choices(actions, weights=probs)[0]
            game.apply_action(state, pick)
            continue
        legal = game.legal_actions(state)
        game.apply_action(state, rng.choice(legal))


def _assert_json_serialisable(payload) -> None:
    json.dumps(payload)


# ---------------------------------------------------------------------------
# 4 in a Row
# ---------------------------------------------------------------------------

class TestFourInARowView:
    def _setup(self):
        game = FourInARowGame()
        state = game.initial_state()
        adapter = FourInARowView()
        return game, state, adapter

    def test_render_data_shape(self):
        game, state, adapter = self._setup()
        data = adapter.render_data(game, state, viewer_pid=0)
        _assert_json_serialisable(data)
        assert data["type"] == "four_in_a_row"
        assert data["rows"] == state.rows
        assert data["cols"] == state.cols
        assert data["connect"] == state.connect
        assert data["grid"] == state.grid
        assert data["current_player"] == 0

    def test_legal_actions_roundtrip(self):
        game, state, adapter = self._setup()
        legal = game.legal_actions(state)
        payload = adapter.legal_actions_payload(game, state)
        assert len(payload) == len(legal)
        decoded = {adapter.encode_action(state, e["raw"]) for e in payload}
        assert decoded == set(legal)

    def test_encode_action_errors(self):
        game, state, adapter = self._setup()
        with pytest.raises(ValueError):
            adapter.encode_action(state, {"kind": "BOGUS", "column": 0})
        with pytest.raises(ValueError):
            adapter.encode_action(state, {"kind": "DROP"})
        with pytest.raises(ValueError):
            adapter.encode_action(state, {"kind": "DROP", "column": 99})

    def test_describe_action(self):
        game, state, adapter = self._setup()
        for a in game.legal_actions(state):
            assert adapter.describe_action(game, a)

    def test_action_schema(self):
        game, state, adapter = self._setup()
        schema = adapter.action_schema(game, state)
        assert schema["type"] == "drop_column"


# ---------------------------------------------------------------------------
# Schotten Totten
# ---------------------------------------------------------------------------

class TestSchottenTottenView:
    def _setup(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        adapter = SchottenTottenView()
        return game, state, adapter

    def test_render_data_shape(self):
        game, state, adapter = self._setup()
        data = adapter.render_data(game, state, viewer_pid=0)
        _assert_json_serialisable(data)
        assert data["type"] == "schotten_totten"
        assert data["viewer_pid"] == 0
        assert data["opponent_pid"] == 1
        assert len(data["frontiers"]) == 9
        assert len(data["hand"]) == len(state.hands[0])
        assert data["opponent_hand_size"] == len(state.hands[1])

    def test_hidden_info_not_leaked(self):
        game, state, adapter = self._setup()
        data = adapter.render_data(game, state, viewer_pid=0)
        for frontier in data["frontiers"]:
            assert "viewer" in frontier["sides"]
            assert "opponent" in frontier["sides"]
        assert "cards" not in data.get("opponent", {})

    def test_legal_actions_roundtrip(self):
        game, state, adapter = self._setup()
        legal = game.legal_actions(state)
        payload = adapter.legal_actions_payload(game, state)
        assert len(payload) == len(legal)
        decoded = {adapter.encode_action(state, e["raw"]) for e in payload}
        assert decoded == set(legal)

    def test_encode_action_errors(self):
        game, state, adapter = self._setup()
        with pytest.raises(ValueError):
            adapter.encode_action(state, {"kind": "BOGUS"})
        with pytest.raises(ValueError):
            adapter.encode_action(state, {"kind": "PLAY"})
        with pytest.raises(ValueError):
            adapter.encode_action(state, {"kind": "CLAIM"})

    def test_describe_action(self):
        game, state, adapter = self._setup()
        for a in game.legal_actions(state):
            assert adapter.describe_action(game, a)

    def test_action_schema(self):
        game, state, adapter = self._setup()
        schema = adapter.action_schema(game, state)
        assert schema["type"] in ("card_to_frontier", "chance")


# ---------------------------------------------------------------------------
# Kingdomino
# ---------------------------------------------------------------------------

class TestKingdominoView:
    def _setup(self):
        game = KingdominoGame(num_players=2, seed=7)
        state = game.initial_state()
        _roll_state_until(
            game, state, 200,
            lambda s: not game.is_chance_node(s),
        )
        return game, state, KingdominoView()

    def test_render_data_shape(self):
        game, state, adapter = self._setup()
        data = adapter.render_data(game, state, viewer_pid=0)
        _assert_json_serialisable(data)
        assert data["type"] == "kingdomino"
        assert "boards" in data
        assert "draft" in data
        assert data["num_players"] == state.num_players

    def test_legal_actions_roundtrip(self):
        game, state, adapter = self._setup()
        legal = game.legal_actions(state)
        payload = adapter.legal_actions_payload(game, state)
        assert len(payload) == len(legal)
        decoded = {adapter.encode_action(state, e["raw"]) for e in payload}
        assert decoded == set(legal)

    def test_encode_action_errors(self):
        game, state, adapter = self._setup()
        with pytest.raises(ValueError):
            adapter.encode_action(state, {"kind": "BOGUS"})
        with pytest.raises(ValueError):
            adapter.encode_action(state, {"kind": "PLACE", "x": 0})
        with pytest.raises(ValueError):
            adapter.encode_action(state, {"kind": "SELECT"})

    def test_describe_action(self):
        game, state, adapter = self._setup()
        for a in game.legal_actions(state):
            assert adapter.describe_action(game, a)


# ---------------------------------------------------------------------------
# Odin
# ---------------------------------------------------------------------------

class TestOdinView:
    def _setup(self):
        game = OdinGame(num_players=3, seed=11)
        state = game.initial_state()
        _roll_state_until(
            game, state, 200,
            lambda s: not game.is_chance_node(s),
        )
        return game, state, OdinView()

    def test_render_data_shape(self):
        game, state, adapter = self._setup()
        data = adapter.render_data(game, state, viewer_pid=0)
        _assert_json_serialisable(data)
        assert data["type"] == "odin"
        assert len(data["hands"]) == state.num_players
        viewer_entry = [h for h in data["hands"] if h["is_viewer"]][0]
        assert viewer_entry["player_id"] == 0
        assert "cards" in viewer_entry
        for entry in data["hands"]:
            if not entry["is_viewer"]:
                assert "cards" not in entry

    def test_legal_actions_roundtrip(self):
        game, state, adapter = self._setup()
        legal = game.legal_actions(state)
        payload = adapter.legal_actions_payload(game, state)
        assert len(payload) == len(legal)
        decoded = {adapter.encode_action(state, e["raw"]) for e in payload}
        assert decoded == set(legal)

    def test_encode_action_errors(self):
        game, state, adapter = self._setup()
        with pytest.raises(ValueError):
            adapter.encode_action(state, {"kind": "BOGUS"})
        with pytest.raises(ValueError):
            adapter.encode_action(state, {"kind": "KEEP"})

    def test_describe_action(self):
        game, state, adapter = self._setup()
        for a in game.legal_actions(state):
            assert adapter.describe_action(game, a)


# ---------------------------------------------------------------------------
# Session smoke test
# ---------------------------------------------------------------------------

def test_build_session_roundtrip():
    from interface.game_session import build_session

    session = build_session(
        "schotten_totten",
        ["human", "random"],
        seed=5,
    )
    payload = session.full_state_message()
    _assert_json_serialisable(payload)
    assert payload["game"] == "schotten_totten"
    assert payload["num_players"] == 2
    assert "render_data" in payload
    assert "legal_actions" in payload


def _odin_viewer_cards(payload):
    viewer = [h for h in payload["render_data"]["hands"] if h["is_viewer"]][0]
    return viewer["player_id"], [
        (card["value"], card["color_index"])
        for card in viewer.get("cards", [])
    ]


def test_odin_all_human_view_tracks_current_human_hand():
    from interface.game_session import build_session

    session = build_session(
        "odin",
        ["human", "human", "human"],
        seed=11,
    )

    assert len({tuple(hand) for hand in session.state.hands}) == 3

    for pid in range(3):
        session.state.current_player = pid
        payload = session.full_state_message()
        viewer_pid, cards = _odin_viewer_cards(payload)
        assert payload["viewer_pid"] == pid
        assert viewer_pid == pid
        assert cards == session.state.hands[pid]


def test_odin_mixed_human_and_models_tracks_human_not_model_hand():
    from interface.game_session import build_session

    session = build_session(
        "odin",
        ["human", "random", "human"],
        seed=17,
    )

    assert len({tuple(hand) for hand in session.state.hands}) == 3
    assert session.agents[1] is not None

    session.state.current_player = 2
    payload = session.full_state_message()
    viewer_pid, cards = _odin_viewer_cards(payload)
    assert payload["viewer_pid"] == 2
    assert viewer_pid == 2
    assert cards == session.state.hands[2]

    session.state.current_player = 1
    payload = session.full_state_message()
    viewer_pid, cards = _odin_viewer_cards(payload)
    assert payload["viewer_pid"] == 0
    assert viewer_pid == 0
    assert cards == session.state.hands[0]


def test_odin_model_only_seats_keep_distinct_observations():
    from interface.game_session import build_session

    session = build_session(
        "odin",
        ["random", "heuristic", "heuristic_tuned"],
        seed=19,
    )

    assert all(agent is not None for agent in session.agents)
    assert all(agent.handles_imperfect_information for agent in session.agents)
    assert len({tuple(hand) for hand in session.state.hands}) == 3

    observations = [
        tuple(session.game.observation(session.state, pid)["hand"])
        for pid in range(3)
    ]
    assert len(set(observations)) == 3


def test_kingdomino_all_human_view_tracks_current_player_without_hidden_hands():
    from interface.game_session import build_session

    session = build_session(
        "kingdomino",
        ["human", "human", "human"],
        seed=7,
    )

    for idx, pid in enumerate(session.state.pick_order):
        session.state.pick_idx = idx
        payload = session.full_state_message()
        data = payload["render_data"]
        assert payload["viewer_pid"] == pid
        assert data["viewer_pid"] == pid
        assert set(data["boards"].keys()) == {"0", "1", "2"}
        assert {
            board["player_id"] for board in data["boards"].values()
        } == {0, 1, 2}


def test_registry_manifest_is_serializable():
    from interface.registry import list_agents_manifest, list_games_manifest

    games = list_games_manifest()
    agents = list_agents_manifest()
    _assert_json_serialisable(games)
    _assert_json_serialisable(agents)
    rl = next(agent for agent in agents if agent["key"] == "rl")
    assert rl["supported_games"] == ["four_in_a_row"]
    kd_d30 = next(agent for agent in agents if agent["key"] == "kingdomino_mcts_trunc_30")
    assert kd_d30["supported_games"] == ["kingdomino"]
    assert all(agent["key"] != "mcts_trunc_16_strong" for agent in agents)
    assert all(agent["key"] != "odin_is_puct_pruned_fast" for agent in agents)
