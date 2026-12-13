from collections import Counter

import pytest

from agents.base import Agent
from engine.config_registry import ConfigRegistry
from engine.game import Game, GameType
from experiments import heuristic_promotion, scoring_runner


class OneDecision(Game):
    name = "Solitaire"
    num_players = 1
    game_type = GameType.SEQUENTIAL | GameType.PERFECT_INFORMATION | GameType.DETERMINISTIC

    def __init__(self, seed=0):
        self.seed = seed

    def initial_state(self):
        return [None]

    def clone_state(self, state):
        return list(state)

    def current_player(self, state):
        return 0

    def legal_actions(self, state):
        return [0, 1] if state[0] is None else []

    def is_terminal(self, state):
        return state[0] is not None

    def rewards(self, state):
        return {0: float(state[0] == 1 and self.seed % 4 != 0)}

    def apply_action(self, state, action):
        old = state[0]
        state[0] = action
        return old

    def undo_action(self, state, token):
        state[0] = token


@pytest.mark.parametrize(
    "candidate_choice,incumbent_choice,promotes", [(1, 0, True), (1, 1, False), (0, 1, False)]
)
def test_solo_promotion_runs_actual_incumbent_on_every_matched_deal(
    monkeypatch, tmp_path, candidate_choice, incumbent_choice, promotes
):
    calls = Counter()

    class Policy(Agent):
        def __init__(self, choice, label):
            super().__init__(label)
            self.choice = choice

        def select_action(self, game, state):
            calls[self.label] += 1
            return self.choice

    monkeypatch.setattr(
        heuristic_promotion,
        "make_heuristic",
        lambda game, weights, label: Policy(weights["choice"], label),
    )
    monkeypatch.setattr(
        scoring_runner, "make_game", lambda *args, **kwargs: OneDecision(kwargs.get("seed", 0))
    )
    registry = ConfigRegistry(str(tmp_path))
    previous = registry.save("solitaire", "heuristic", {"choice": incumbent_choice})
    registry.mark_best("solitaire", "heuristic", version=previous.version)
    candidate = registry.save(
        "solitaire",
        "heuristic",
        {"choice": candidate_choice},
        metadata=dict(
            schedule="tuning-v2",
            fitness_seed=0,
            generations=1,
            games_per_eval=4,
            seed_batch_stride=0,
            validation_seed=9999,
            validation_games=0,
        ),
    )
    result = heuristic_promotion.promote_heuristic_config_if_better(
        game_key="solitaire",
        candidate=candidate,
        config_dir=str(tmp_path),
        suite_name="promotion",
        profile_name="default",
        max_turns=5,
    )
    assert result.promoted == promotes
    assert {
        pair["seed"]
        for pair in result.candidate_scorecard["metadata"]["paired_comparison"]["pairs"]
    } == heuristic_promotion.reserved_deals("solitaire", "promotion", 0)
    pair = result.candidate_scorecard["metadata"]["paired_comparison"]
    assert pair["complete"] and pair["completed_pairs"] == pair["attempted_pairs"] == 64
    assert sum(calls.values()) == 128 and len(calls) == 2
    assert pair["candidate_fingerprint"] and pair["incumbent_fingerprint"]
    assert registry.load_best("solitaire", "heuristic").version == (
        candidate.version if promotes else previous.version
    )


def test_promoted_legacy_policy_matches_production(tmp_path):
    from agents.defaults import load_best_heuristic_weights, make_heuristic
    from agents.solitaire_heuristic_agent import SolitaireHeuristicAgent
    from cli.tune_heuristic import HEURISTIC_WEIGHTS, _load_default_weights
    from games.registry import make_game

    _load_default_weights()
    game = make_game("solitaire_legacy", seed=2)
    weights = dict(HEURISTIC_WEIGHTS["solitaire_legacy"])
    registry = ConfigRegistry(str(tmp_path))
    entry = registry.save("solitaire_legacy", "heuristic", weights)
    registry.mark_best("solitaire_legacy", "heuristic", version=entry.version)
    assert load_best_heuristic_weights(game, config_dir=str(tmp_path)) == weights
    scored = heuristic_promotion._heuristic_factory(weights, "candidate")(game, 2)
    deployed = make_heuristic(game=game, config_dir=str(tmp_path))
    assert type(scored) is type(deployed) is SolitaireHeuristicAgent
    assert scored.action_policy_mode == deployed.action_policy_mode
    assert scored.select_action(game, game.initial_state()) == deployed.select_action(
        game, game.initial_state()
    )


def test_cli_prints_zero_decision_promotion_result(tmp_path, monkeypatch, capsys):
    import sys

    from cli.promote_heuristic_config import main
    from games.solitaire.evaluation import DEFAULT_WEIGHTS

    registry = ConfigRegistry(str(tmp_path))
    registry.save("solitaire", "heuristic", dict(DEFAULT_WEIGHTS))
    monkeypatch.setattr(
        sys,
        "argv",
        ["promote", "--game", "solitaire", "--config-dir", str(tmp_path), "--max-turns", "0"],
    )
    main()
    out = capsys.readouterr().out
    assert "kept incumbent" in out and "avg=unavailable p95=unavailable" in out
