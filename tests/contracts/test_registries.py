"""Check public capabilities against their consumers using real, small constructions."""

import json
from dataclasses import replace
from typing import get_args, get_type_hints

import pytest

from agents.defaults import VALID_AGENT_KEYS, create_agent
from agents.determinization import DeterminizationWrapper
from agents.model_catalog import MODEL_CATALOG, model_keys
from cli.train_search_policy import SUPERVISED_GAMES
from engine.errors import UnknownAgentError, UnknownGameError
from engine.game import GameType
from experiments.search_benchmarking import search_model_keys
from games.registry import get_game_keys, get_game_spec, list_games_manifest, make_game
from interface import registry as web
from interface.game_session import build_session
from interface.render_types import RenderData
from strategy.adapters.registry import get_strategy_adapter, strategy_game_keys

KEYS = get_game_keys()
SPECS = [get_game_spec(key) for key in KEYS]
WEB_KEYS = [spec.key for spec in SPECS if spec.renderer is not None]


def test_declared_capabilities_match_manifests():
    core = list_games_manifest()
    assert [row["key"] for row in core] == list(KEYS)
    assert len(set(KEYS)) == len(KEYS)
    assert [row["key"] for row in web.list_games_manifest()] == WEB_KEYS
    assert {spec.key for spec in SPECS if spec.atlas} == set(strategy_game_keys())
    assert {spec.key for spec in SPECS if spec.supervised} == set(SUPERVISED_GAMES)
    agents = web.list_agents_manifest()
    assert [row["key"] for row in agents] == list(MODEL_CATALOG)
    assert (
        set(search_model_keys()) == set(VALID_AGENT_KEYS) == set(model_keys(category="framework"))
    )
    for entry in agents:
        descriptor = MODEL_CATALOG[entry["key"]]
        assert entry["is_human"] == (descriptor.key == "human")
        assert entry["supported_games"] == (
            list(descriptor.supported_games) if descriptor.supported_games is not None else None
        )
        for flag in ("experimental", "diagnostic", "deprecated"):
            assert entry[flag] == getattr(descriptor, flag)


@pytest.mark.parametrize("key", KEYS)
def test_identity_and_limits(key):
    spec = get_game_spec(key)
    assert spec.key == key and spec.min_players <= spec.default_players <= spec.max_players
    assert make_game(key).num_players == spec.default_players
    for invalid in [spec.min_players - 1, spec.max_players + 1, True, 2.0]:
        with pytest.raises(ValueError):
            make_game(key, num_players=invalid)
    for reserved in ("seed", "num_players"):
        with pytest.raises(ValueError):
            spec.instantiate(extra={reserved: 1})
    entry = next(row for row in list_games_manifest() if row["key"] == key)
    for name, value in entry.items():
        assert getattr(spec, name) == value
    if key in WEB_KEYS:
        item = next(row for row in web.list_games_manifest() if row["key"] == key)
        assert all(item[name] == value for name, value in entry.items())
        assert web.get_game_spec(key).core_spec == spec
    if spec.atlas:
        adapter = get_strategy_adapter(key)
        game = make_game(key, seed=19)
        state = game.initial_state()
        pid = game.current_player(state)
        action = game.legal_actions(state)[0]
        assert adapter.game_key == key
        json.dumps(
            [
                adapter.state_features(game, state, pid),
                adapter.action_features(game, state, pid, action),
            ],
            allow_nan=False,
        )
    else:
        with pytest.raises(ValueError):
            get_strategy_adapter(key)


@pytest.mark.parametrize(
    "key,count", [(s.key, n) for s in SPECS for n in range(s.min_players, s.max_players + 1)]
)
def test_position_contract_for_each_player_count(key, count):
    game = make_game(key, num_players=count, seed=19)
    assert game.num_players == count
    state = game.initial_state()
    clone = game.clone_state(state)
    assert clone is not state

    def snapshot(position):
        return (
            game.state_key(position),
            game.current_player(position),
            list(game.legal_actions(position)),
            game.legal_actions_mask(position),
            [game.observation_tensor(position, p) for p in range(count)],
        )

    initial = snapshot(state)
    assert snapshot(clone) == initial
    actions = initial[2]
    action = actions[0]
    code = game.action_to_int(state, action)
    assert game.int_to_action(state, code) == action
    assert initial[3][code] == 1 and sum(initial[3]) == len(actions)
    token = game.apply_action(state, action)
    assert snapshot(clone) == initial
    game.undo_action(state, token)
    assert snapshot(state) == initial
    if key in WEB_KEYS:
        session = build_session(key, ["human"] * count, seed=19)
        body = session.full_state_message()
        data = body["render_data"]
        assert data["type"] == get_game_spec(key).renderer
        assert session.agents == [None] * count
        assert not session.full_state_message(-1)["legal_actions"]
        assert (
            session.adapter.encode_action(session.state, body["legal_actions"][0]["raw"]) in actions
        )
        json.dumps(body, allow_nan=False)


@pytest.mark.parametrize("key", WEB_KEYS)
def test_web_defaults_match_render_contract(key):
    spec = web.get_game_spec(key)
    opts = {name: info["default"] for name, info in spec.options_schema.items()}
    session = build_session(key, ["human"] * spec.default_players, seed=19, game_options=opts)
    expected = build_session(key, ["human"] * spec.default_players, seed=19)
    assert session.render_payload() == expected.render_payload()
    # Both variants of Klondike deliberately share a renderer.

    contracts = {get_args(get_type_hints(view)["type"])[0]: view for view in get_args(RenderData)}
    for viewer in (0, -1):
        render = session.render_payload(viewer)
        assert render.keys() >= contracts[render["type"]].__required_keys__
        assert session.full_state_message(viewer)["viewer_pid"] == viewer
        if key == "schotten_totten" and viewer == -1:
            # Frontiers use seat zero for board orientation only.
            assert render["viewer_pid"] == 0 and render["hand"] == []
        else:
            assert render["viewer_pid"] == viewer


@pytest.mark.parametrize("model", VALID_AGENT_KEYS)
@pytest.mark.parametrize("key", KEYS)
def test_agent_construction_and_private_information(key, model, monkeypatch):
    spec = get_game_spec(key)
    desc = MODEL_CATALOG[model]
    game = make_game(key, seed=19)
    if desc.supported_games is not None and key not in desc.supported_games:
        with pytest.raises(ValueError):
            build_session(key, [model] * spec.default_players, seed=19)
        return
    agent = create_agent(model, game=game, seed=19)
    internal = desc.family == "is_puct" or model == "belief_alphabeta"
    assert agent.handles_imperfect_information is internal
    if key in WEB_KEYS:
        from engine.seeds import derive_seed
        from interface.game_session import BROWSER_SEED_VERSION

        web_spec = web.get_agent_spec(model)
        received = []

        def observe(game, label, seed):
            received.append(seed)
            return web_spec.factory(game, label, seed=seed)

        monkeypatch.setitem(web.DEFAULT_AGENTS, model, replace(web_spec, factory=observe))
        session = build_session(key, [model] * spec.default_players, seed=19)
        assert received == [
            derive_seed(19, f"{BROWSER_SEED_VERSION}.agent.{i}")
            for i in range(spec.default_players)
        ]
        for live in session.agents:
            external = GameType.IMPERFECT_INFORMATION in game.game_type and not internal
            assert isinstance(live, DeterminizationWrapper) is external
            assert type(live.inner if external else live) is type(agent)
            if external:
                assert live.num_worlds == (4 if key in ("solitaire", "solitaire_legacy") else 20)


def test_unknown_keys_humans_and_incompatible_seats(monkeypatch):
    with pytest.raises(UnknownGameError):
        make_game("missing")
    for key in ("human", "missing"):
        with pytest.raises(UnknownAgentError):
            create_agent(key)
    with pytest.raises(KeyError):
        web.get_agent_spec("missing")
    limited = replace(web.get_agent_spec("random"), supported_games=("checkers",))
    monkeypatch.setitem(web.DEFAULT_AGENTS, "random", limited)
    with pytest.raises(ValueError, match="does not support"):
        build_session("odin", ["human", "random"], seed=19)


def test_nondefault_options_and_incompatible_board_sizes():
    assert (
        build_session(
            "odin", ["human"] * 3, seed=3, game_options={"point_limit": 7}
        ).render_payload()["point_limit"]
        == 7
    )
    duel = build_session("kingdomino", ["human"] * 2, seed=3, game_options={"board_size": 7})
    assert duel.game._board_size == 7
    with pytest.raises(ValueError):
        make_game("kingdomino", num_players=3, board_size=7)
