from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import pytest

from agents.defaults import load_preferred_heuristic_weights
from cli.score_agents import _validate_model_keys
from engine.config_registry import ConfigRegistry
from experiments.heuristic_promotion import promote_heuristic_config_if_better
from experiments.scoring import (
    build_scoring_cases,
    get_scoring_suite,
    override_suite,
    score_agent_keys,
)
from experiments.scoring_runner import (
    candidate_has_top_reward,
    candidate_rank_from_rewards,
    winner_from_rewards,
)
from games.four_in_a_row.evaluation import DEFAULT_WEIGHTS
from games.four_in_a_row.game import FourInARowGame
from rl.four_in_a_row_score import _promotion_gates, score_four_in_a_row_checkpoint


def test_score_agent_keys_reports_strength_and_latency():
    scorecard = score_agent_keys(
        game_key="four_in_a_row",
        candidate_key="heuristic",
        opponent_keys=["random"],
        suite_name="smoke",
        profile_name="tiny",
        seed=1,
        max_turns=80,
    )

    payload = scorecard.to_dict()
    assert payload["total_games"] == 2
    assert 0.0 <= payload["avg_reward"] <= 1.0
    assert 1.0 <= payload["avg_rank"] <= 2.0
    assert 0.0 <= payload["top_reward_rate"] <= 1.0
    assert payload["clean_game_rate"] == 1.0
    assert payload["avg_decision_ms"] >= 0.0
    assert payload["p95_decision_ms"] >= 0.0
    assert payload["opponents"][0]["opponent"] == "random"
    integrity = payload["metadata"]["integrity"]
    assert integrity["fair_wrapping"] is True
    assert integrity["profile"] == "tiny"
    assert integrity["promotion_eligible"] is False


def test_seeded_random_scorecards_reproduce_game_results():
    kwargs = {
        "game_key": "four_in_a_row",
        "candidate_key": "random",
        "opponent_keys": ["random"],
        "suite_name": "smoke",
        "profile_name": "tiny",
        "seed": 91,
        "max_turns": 80,
    }
    first = score_agent_keys(**kwargs).opponents[0].games
    second = score_agent_keys(**kwargs).opponents[0].games

    def outcomes(games):
        return [
            (game.seed, game.candidate_seat, game.winner, game.turns, game.rewards)
            for game in games
        ]

    assert outcomes(first) == outcomes(second)


def test_score_agent_keys_rotates_candidate_through_multiplayer_seats():
    scorecard = score_agent_keys(
        game_key="kingdomino",
        candidate_key="random",
        opponent_keys=["random"],
        suite_name="smoke",
        profile_name="tiny",
        seed=11,
        num_players=3,
        max_turns=1_000,
    )

    payload = scorecard.to_dict()
    games = payload["opponents"][0]["games"]
    assert payload["num_players"] == 3
    assert payload["total_games"] == 3
    assert 1.0 <= payload["avg_rank"] <= 3.0
    assert {game["candidate_seat"] for game in games} == {0, 1, 2}


def test_score_agent_keys_records_opening_cases():
    scorecard = score_agent_keys(
        game_key="four_in_a_row",
        candidate_key="random",
        opponent_keys=["random"],
        suite_name="smoke",
        profile_name="tiny",
        seed=12,
        max_turns=80,
        opening_suite="tactical",
        opening_limit=1,
    )

    payload = scorecard.to_dict()
    games = payload["opponents"][0]["games"]
    assert payload["metadata"]["case_keys"] == ["take_horizontal_win"]
    assert {game["opening"] for game in games} == {"take_horizontal_win"}
    assert all(game["opening_moves"] for game in games)


def test_opening_cases_repeat_when_games_per_opponent_is_overridden():
    suite = override_suite(
        get_scoring_suite("smoke"),
        opening_suite="tactical",
        opening_limit=1,
        games_per_opponent=2,
    )

    cases = build_scoring_cases("four_in_a_row", suite)

    assert [case.key for case in cases] == [
        "take_horizontal_win#r1",
        "take_horizontal_win#r2",
    ]


def test_multiplayer_rank_metrics_handle_ties():
    rewards = {0: 0.7, 1: 0.9, 2: 0.7, 3: 0.2}

    assert winner_from_rewards(rewards) == 1
    assert candidate_rank_from_rewards(rewards, 0) == 2.5
    assert not candidate_has_top_reward(rewards, 0)
    assert candidate_rank_from_rewards(rewards, 1) == 1.0
    assert candidate_has_top_reward(rewards, 1)


def test_single_player_scoring_treats_zero_reward_as_loss():
    rewards = {0: 0.0}

    assert winner_from_rewards(rewards) is None
    assert candidate_rank_from_rewards(rewards, 0) == 1.0
    assert not candidate_has_top_reward(rewards, 0)


def test_score_agent_keys_supports_single_player_games():
    scorecard = score_agent_keys(
        game_key="solitaire",
        candidate_key="random",
        opponent_keys=["random"],
        suite_name="smoke",
        profile_name="tiny",
        seed=2,
        max_turns=5,
    )

    payload = scorecard.to_dict()
    assert payload["num_players"] == 1
    assert payload["total_games"] == 1
    assert payload["draws"] == 0
    assert payload["wins"] + payload["losses"] == 1
    assert {game["candidate_seat"] for game in payload["opponents"][0]["games"]} == {0}
    assert payload["opponents"][0]["opponent"] == "single_player"
    assert payload["metadata"]["ignored_opponents"] == ["random"]
    assert payload["metadata"]["integrity"]["single_player"] is True


def test_score_agent_keys_applies_latency_gates():
    scorecard = score_agent_keys(
        game_key="four_in_a_row",
        candidate_key="heuristic",
        opponent_keys=["random"],
        suite_name="smoke",
        profile_name="tiny",
        seed=2,
        max_turns=80,
        max_avg_decision_ms=-1.0,
    )

    latency_gate = next(g for g in scorecard.gates if g.name == "avg_decision_ms")
    assert not latency_gate.passed
    assert not scorecard.passed


def test_preferred_heuristic_weights_use_best_before_latest(tmp_path):
    registry = ConfigRegistry(base_dir=str(tmp_path))
    first = registry.save(
        "four_in_a_row",
        "heuristic",
        {**DEFAULT_WEIGHTS, "piece_center": 1.0},
    )
    registry.save(
        "four_in_a_row",
        "heuristic",
        {**DEFAULT_WEIGHTS, "piece_center": 2.0},
    )
    registry.mark_best("four_in_a_row", "heuristic", version=first.version)

    weights = load_preferred_heuristic_weights(
        FourInARowGame(),
        config_dir=str(tmp_path),
    )

    assert weights is not None
    assert weights["piece_center"] == 1.0


def test_heuristic_promotion_rejects_non_promotion_suite(tmp_path):
    registry = ConfigRegistry(base_dir=str(tmp_path))
    first = registry.save(
        "four_in_a_row",
        "heuristic",
        {**DEFAULT_WEIGHTS, "piece_center": 1.0},
    )

    first_result = promote_heuristic_config_if_better(
        game_key="four_in_a_row",
        candidate=first,
        config_dir=str(tmp_path),
        suite_name="smoke",
        seed=3,
        max_turns=80,
    )
    assert not first_result.promoted
    assert first_result.candidate_scorecard["total_games"] > 0
    assert first_result.candidate_scorecard["opponents"]
    assert first_result.candidate_scorecard["metadata"]["integrity"]["promotion_eligible"] is False
    with pytest.raises(FileNotFoundError):
        registry.load_best("four_in_a_row", "heuristic")


@pytest.mark.slow
def test_first_heuristic_promotion_uses_single_canonical_heuristic_opponent(tmp_path):
    registry = ConfigRegistry(base_dir=str(tmp_path))
    candidate = registry.save(
        "four_in_a_row",
        "heuristic",
        {**DEFAULT_WEIGHTS, "piece_center": 1.0},
    )

    result = promote_heuristic_config_if_better(
        game_key="four_in_a_row",
        candidate=candidate,
        config_dir=str(tmp_path),
        suite_name="promotion",
        profile_name="default",
        seed=5,
        max_turns=80,
    )

    opponents = [row["opponent"] for row in result.candidate_scorecard["opponents"]]
    assert opponents == ["heuristic"]
    assert "excluded_default_opponents" not in result.candidate_scorecard["metadata"]


def test_rl_checkpoint_score_rejects_missing_dataset_provenance(tmp_path):
    dataset = tmp_path / "validation.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="provenance sidecar"):
        score_four_in_a_row_checkpoint(
            checkpoint_dir=str(tmp_path / "missing_checkpoint"),
            dataset_path=str(dataset),
        )


def test_rl_checkpoint_score_rejects_dataset_provenance_hash_mismatch(tmp_path):
    dataset = tmp_path / "validation.jsonl"
    dataset.write_text("{}\n", encoding="utf-8")
    sidecar = tmp_path / "validation.jsonl.provenance.json"
    sidecar.write_text(
        json.dumps(
            {
                "schema": "search_dataset_provenance.v1",
                "role": "validation",
                "dedupe": True,
                "hash_split": True,
                "held_out": True,
                "output_examples": 1,
                "dataset_sha256": "not-the-current-file-hash",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="hash does not match"):
        score_four_in_a_row_checkpoint(
            checkpoint_dir=str(tmp_path / "missing_checkpoint"),
            dataset_path=str(dataset),
        )


def test_rl_promotion_gates_include_tactical_holdout_accuracy() -> None:
    evaluation = SimpleNamespace(
        tactical_accuracy=1.0,
        tactical_holdout_accuracy=0.5,
        policy_top1=1.0,
        policy_top3=1.0,
    )
    scorecard = {
        "clean_game_rate": 1.0,
        "metadata": {"integrity": {"promotion_eligible": True}},
        "opponents": [
            {"opponent": "heuristic", "avg_reward": 1.0},
            {"opponent": "heuristic_tuned", "avg_reward": 1.0},
            {"opponent": "mcts_trunc_8_fast", "avg_reward": 1.0},
            {"opponent": "alphabeta", "avg_reward": 1.0},
        ],
    }

    gates = _promotion_gates(
        evaluation=evaluation,
        scorecard=scorecard,
        require_policy_metrics=True,
        dataset_provenance={"role": "validation"},
    )

    holdout_gate = next(gate for gate in gates if gate["name"] == "tactical_holdout_accuracy")
    assert holdout_gate["passed"] is False
    assert holdout_gate["threshold"] == 1.0


def test_score_agents_rejects_removed_rl_alias() -> None:
    parser = argparse.ArgumentParser()

    with pytest.raises(SystemExit):
        _validate_model_keys(parser, ["rl_forced"], include_diagnostics=True)


def test_score_agents_rejects_removed_rules_aliases() -> None:
    parser = argparse.ArgumentParser()

    with pytest.raises(SystemExit):
        _validate_model_keys(
            parser,
            ["heuristic_rules", "alphabeta_rules", "mcts_rules"],
            include_diagnostics=False,
        )


def test_scorecard_records_effective_budgets_both_sides():
    card = score_agent_keys(
        game_key="four_in_a_row",
        candidate_key="alphabeta",
        opponent_keys=["alphabeta"],
        suite_name="smoke",
        profile_name="tiny",
        alphabeta_time_limit_sec=0.001,
        seed=87,
    )
    settings = card.opponents[0].effective_configuration
    assert settings["candidate"]["time_limit_sec"] == 0.001
    assert settings["opponents"][0]["time_limit_sec"] == 0.001
    assert card.metadata["provenance"]["source_sha256"]
    assert card.metadata["integrity"]["requested_profile"]["alphabeta_time_limit_sec"] == 0.001


def test_default_scorecard_uses_the_playing_profile():
    card = score_agent_keys(
        game_key="solitaire",
        candidate_key="random",
        suite_name="smoke",
        games_per_opponent=1,
        seed=19,
    )
    assert card.profile == "tournament"
    assert card.metadata["integrity"]["pimc_worlds"] == 4
