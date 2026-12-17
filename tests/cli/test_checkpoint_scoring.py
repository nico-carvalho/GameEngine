"""Regression coverage from tests/test_cleanup.py at 11ff0c4."""

from __future__ import annotations

import sys

import pytest


@pytest.mark.slow
@pytest.mark.parametrize("checkpoint_name", ["model-base", "checkpoint.pt"])
def test_rl_checkpoint_scoring_uses_dedicated_factories(monkeypatch, tmp_path, checkpoint_name):
    from agents.model_catalog import MODEL_CATALOG
    from rl.four_in_a_row_eval import RLEvalReport
    from rl.games.four_in_a_row import qualification as scoring

    loaded = []
    checkpoint = tmp_path / checkpoint_name

    def snapshot(checkpoint_path):
        from rl.four_in_a_row_cnn import InferenceSnapshot

        loaded.append(checkpoint_path)
        return InferenceSnapshot({}, None, "test")

    monkeypatch.setattr(scoring, "load_snapshot", snapshot)

    def load_policy(*, _snapshot):
        assert _snapshot.sha256 == "test"
        return lambda game, state: game.legal_actions(state)[0]

    monkeypatch.setattr(scoring, "load_four_in_a_row_state_policy_fn", load_policy)
    monkeypatch.setattr(
        scoring,
        "evaluate_four_in_a_row_checkpoint",
        lambda **_: RLEvalReport(str(checkpoint), 0.0, 0, 4),
    )
    result = scoring.score_four_in_a_row_checkpoint(
        checkpoint_dir=str(checkpoint),
        dataset_path=None,
        opening_limit=1,
        games_per_pair=1,
        profile="tiny",
        seed=9,
    )
    expected_path = (
        checkpoint if checkpoint.suffix == ".pt" else checkpoint / "four_in_a_row/latest.pt"
    )
    assert loaded == [expected_path]
    assert result["scorecard"]["total_games"] == 8
    assert result["scorecard"]["clean_game_rate"] == 1.0
    assert {row["opponent"] for row in result["pairs"]} == {
        "heuristic",
        "heuristic_tuned",
        "mcts_trunc_8_fast",
        "alphabeta",
    }
    assert result["scorecard"]["metadata"]["integrity"]["candidate_role"] == "pure_rl_checkpoint"
    assert not result["promotion_passed"]
    assert "rl" not in MODEL_CATALOG


def test_checkpoint_score_cli_prints_gates_without_numeric_fields(monkeypatch, capsys):
    from cli import score_rl_checkpoint

    result = {
        "promotion_passed": False,
        "score": 0.0,
        "hard_gate_score": 0.0,
        "components": {
            "tactical_accuracy": 0.0,
            "tactical_holdout_accuracy": None,
            "policy_top1": None,
            "policy_top3": None,
            "value_mae": None,
            "avg_play_reward": 0.0,
            "avg_decision_ms": 0.1,
            "p95_decision_ms": 0.2,
        },
        "gates": [{"name": "independent_training_lineage", "passed": False}],
    }
    from dataclasses import replace

    from rl.registry import LEARNERS

    spec = LEARNERS["four_in_a_row"]
    monkeypatch.setitem(LEARNERS, spec.key, replace(spec, promotion=lambda **_: result))
    monkeypatch.setattr(sys, "argv", ["score", "--checkpoint-dir", "model"])
    score_rl_checkpoint.main()
    assert "FAIL independent_training_lineage: n/a >= n/a" in capsys.readouterr().out
