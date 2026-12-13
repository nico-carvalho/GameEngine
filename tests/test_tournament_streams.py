"""Test public tournament execution through both serial and process paths."""

from agents.random_agent import RandomAgent
from engine.parallel import AgentFactory, GameFactory
from experiments.tournament import Tournament


def _constant(game, state, pid):
    return 0.0


def _trace(parallel, factories):
    game = GameFactory("four_in_a_row")
    result = Tournament(
        game(),
        {label: RandomAgent() for label in factories},
        games_per_matchup=8,
        seed=13,
        game_factory=game,
        agent_factories=factories,
        parallel=parallel,
        num_workers=2,
        verbose=False,
    ).run()
    return [[m.action for m in r.moves] for r in result.matches]


def test_tournament_public_paths_agree():
    factories = {key: AgentFactory("random") for key in "AB"}
    serial = _trace(False, factories)
    assert len(serial) == 16 and len({tuple(row) for row in serial}) > 1
    assert _trace(True, factories) == serial


def test_tournament_preserves_explicit_heuristic():
    factories = {"A": AgentFactory("heuristic", evaluator=_constant), "B": AgentFactory("random")}
    assert _trace(True, factories) == _trace(False, factories)


def test_tournament_uses_promoted_factory_in_both_modes(tmp_path):
    from engine.config_registry import ConfigRegistry
    from games.four_in_a_row.evaluation import DEFAULT_WEIGHTS

    reg = ConfigRegistry(str(tmp_path))
    reg.save("four_in_a_row", "heuristic", {**DEFAULT_WEIGHTS, "piece_center": -100})
    reg.mark_best("four_in_a_row", "heuristic")
    factories = {
        "A": AgentFactory("heuristic", config_dir=str(tmp_path)),
        "B": AgentFactory("random"),
    }
    assert _trace(True, factories) == _trace(False, factories)
