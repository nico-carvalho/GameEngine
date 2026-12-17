"""Exercise the actual CLI recipes and Windows-compatible serialization."""

import multiprocessing
import sys

import pytest

from agents.defaults import TOURNAMENT, VALID_AGENT_KEYS, AgentRequest, create_agent
from cli import run_tournament
from experiments.parallel import AgentFactory, match_agents
from experiments.search_benchmarking import resolved_agent_settings
from games.registry import get_game_keys, make_game, spec_for_game


def _describe(case):
    game_factory, recipes = case
    game = game_factory(seed=42)
    agents = match_agents(game, recipes, 88)
    return [(type(agent).__name__, resolved_agent_settings(agent, game)) for agent in agents]


def _cli_case(monkeypatch, key, parallel):
    class Captured(Exception):
        pass

    def capture(**kwargs):
        assert kwargs["parallel"] == parallel
        raise Captured(kwargs["game_factory"], list(kwargs["agent_factories"].values()))

    monkeypatch.setattr(run_tournament, "Tournament", capture)
    args = ["tournament", "--game", key, "--agents", *VALID_AGENT_KEYS, "--seed", "42"]
    if parallel:
        args += ["--parallel", "--workers", "2"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(Captured) as result:
        run_tournament.main()
    return result.value.args


@pytest.mark.multiprocess
def test_cli_serial_and_spawned_tournament_settings(monkeypatch):
    cases = []
    expected = []
    for key in get_game_keys():
        game = make_game(key, seed=42)
        serial = _cli_case(monkeypatch, key, False)
        parallel = _cli_case(monkeypatch, key, True)
        assert serial[1] == parallel[1]
        cases.append(parallel)
        settings = []
        for seat, model in enumerate(VALID_AGENT_KEYS):
            agent = create_agent(
                model, game, profile=TOURNAMENT, seed=88 + seat, label=serial[1][seat].label
            )
            if key == "solitaire_legacy" and model in {"alphabeta", "belief_alphabeta"}:
                assert agent.depth == 2
            settings.append((type(agent).__name__, resolved_agent_settings(agent, game)))
        assert _describe(serial) == settings
        expected.append(settings)
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        assert pool.map(_describe, cases) == expected


def test_overrides_and_private_boundaries():
    game = make_game("odin", seed=3)
    assert AgentRequest("mcts_trunc_8_fast")(game=game).search.time_limit_sec is not None
    for cutoff in (-1, 0, 8):
        agent = AgentRequest(
            "mcts_trunc_8_fast",
            overrides=(("time_limit_sec", None), ("rollout_truncation_depth", cutoff)),
        )(game=game)
        assert agent.search.time_limit_sec is None
        assert agent.search.rollout_truncation_depth == cutoff
    for key, value in (
        ("allow_imperfect_reuse", True),
        ("iterations", None),
        ("depth", 3),
        ("rollout_truncation_depth", -2),
    ):
        with pytest.raises(ValueError):
            AgentRequest("mcts", overrides=((key, value),))


@pytest.mark.parametrize(
    "options", [{"iterations": True}, {"time_limit_sec": 0}, {"allow_imperfect_reuse": True}]
)
def test_legacy_factories_validate_shared_overrides(options):
    with pytest.raises(ValueError):
        AgentFactory("mcts", **options)(seed=19, game=make_game("odin"))


def test_variant_identity_is_independent_of_label(tmp_path):
    from agents.defaults import load_best_heuristic_weights
    from engine.config_registry import ConfigRegistry
    from games.solitaire.game import SolitaireGame

    class Renamed(SolitaireGame):
        name = "Translated"

    game = Renamed(rules_variant="legacy_any_rank")
    spec = spec_for_game(game)
    assert spec.game_factory().rules_variant == game.rules_variant
    configs = ConfigRegistry(str(tmp_path))
    for key, weight in (("solitaire", 1.0), ("solitaire_legacy", 2.0)):
        entry = configs.save(key, "heuristic", {"test_weight": weight})
        configs.mark_best(key, "heuristic", version=entry.version)
    assert load_best_heuristic_weights(game, config_dir=str(tmp_path)) == {"test_weight": 2.0}
    assert load_best_heuristic_weights(SolitaireGame(), config_dir=str(tmp_path)) == {
        "test_weight": 1.0
    }
    assert (spec.family, spec.key) == ("solitaire", "solitaire_legacy")
    assert type(AgentRequest("heuristic")(game=game)).__name__ == "SolitaireHeuristicAgent"
    with pytest.raises(ValueError):
        make_game("solitaire", rules_variant="legacy_any_rank")
    for option in (True, 0, 1.2):
        with pytest.raises(ValueError):
            make_game("odin", point_limit=option)
