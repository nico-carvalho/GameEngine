"""Tests for the RL course helpers and hardened scoring education CLIs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from games.registry import get_game_keys
from rl.learn.common.game_metrics import metric_profile_for_game
from rl.learn.experiments.exp_000_game_probe import GameProbeConfig
from rl.learn.experiments.exp_000_game_probe import run as run_game_probe
from rl.learn.experiments.exp_002_metric_matrix import MetricMatrixConfig
from rl.learn.experiments.exp_002_metric_matrix import run as run_metric_matrix
from rl.learn.experiments.exp_003_dataset_audit import audit_dataset
from rl.learn.experiments.exp_004_score_explainer import explain_score_payload
from rl.provenance import (
    file_sha256,
    load_dataset_provenance,
    load_promotion_provenance,
    write_dataset_provenance,
)
from rl.search_data import SearchDataExample


def test_metric_profiles_cover_registered_games() -> None:
    for game_key in get_game_keys():
        profile = metric_profile_for_game(game_key)
        assert profile.game_key == game_key
        assert profile.primary_metrics
        assert profile.promotion_metrics
        assert profile.invalid_metrics


def test_metric_profile_invalid_game_raises_clear_error() -> None:
    with pytest.raises(ValueError, match="unknown metric profile"):
        metric_profile_for_game("missing_game")


def test_game_probe_works_for_all_game_keys() -> None:
    for game_key in get_game_keys():
        report = run_game_probe(GameProbeConfig(game_key=game_key, seed=1))
        assert report["game"] == game_key
        assert report["metric_profile"]["game_key"] == game_key
        assert "reward_convention" in report
        assert "action_space" in report


def test_dataset_audit_validates_matching_provenance(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "validation.jsonl")
    training = tmp_path / "training.jsonl"
    row = json.loads(dataset.read_text(encoding="utf-8").splitlines()[0])
    row["observation"][35 * 3 : 37 * 3] = [0, 1, 0, 0, 0, 1]  # distinct legal two-disc board
    training.write_text(json.dumps(row) + "\n", encoding="utf-8")
    sha = _sha256(dataset)
    Path(f"{dataset}.provenance.json").write_text(
        json.dumps(
            {
                "schema": "search_dataset_provenance.v1",
                "generated_by": "cli.prepare_rl_dataset",
                "training_dataset": str(training),
                "training_dataset_sha256": file_sha256(training),
                "role": "validation",
                "dataset_sha256": sha,
                "dedupe": True,
                "hash_split": True,
                "held_out": True,
                "partition_schema": "model_inputs.v4",
                "output_examples": 1,
            }
        ),
        encoding="utf-8",
    )
    report = audit_dataset(dataset, require_provenance=True)
    assert report["provenance_valid"] is True
    assert report["promotion_ready"] is True
    assert report["preparation_flags"]["dedupe"] is True
    assert report["preparation_flags"]["hash_split"] is True
    assert report["preparation_flags"]["held_out"] is True


def test_dataset_audit_flags_missing_or_mismatched_provenance(tmp_path: Path) -> None:
    missing = _write_dataset(tmp_path / "missing_sidecar.jsonl")
    with pytest.raises(ValueError, match="missing provenance"):
        audit_dataset(missing, require_provenance=True)

    mismatched = _write_dataset(tmp_path / "bad_sidecar.jsonl")
    Path(f"{mismatched}.provenance.json").write_text(
        json.dumps(
            {
                "schema": "search_dataset_provenance.v1",
                "role": "validation",
                "dataset_sha256": "not-the-real-hash",
                "dedupe": True,
                "hash_split": True,
                "held_out": True,
                "partition_schema": "model_inputs.v4",
            }
        ),
        encoding="utf-8",
    )
    report = audit_dataset(mismatched)
    assert report["provenance_valid"] is False
    assert report["provenance_errors"]
    with pytest.raises(ValueError, match="dataset_sha256"):
        audit_dataset(mismatched, require_provenance=True)


def test_dataset_audit_requires_promotion_safe_provenance(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "train_only.jsonl")
    sha = _sha256(dataset)
    Path(f"{dataset}.provenance.json").write_text(
        json.dumps(
            {
                "schema": "search_dataset_provenance.v1",
                "generated_by": "custom_transform",
                "role": "train",
                "dataset_sha256": sha,
                "dedupe": False,
                "hash_split": False,
                "held_out": False,
                "output_examples": 1,
            }
        ),
        encoding="utf-8",
    )

    report = audit_dataset(dataset)

    assert report["provenance_valid"] is True
    assert report["promotion_ready"] is False
    assert report["provenance_promotion_errors"]
    with pytest.raises(ValueError, match="role='validation'"):
        audit_dataset(dataset, require_provenance=True)


def test_shared_provenance_helper_writes_and_validates_promotion_sidecar(
    tmp_path: Path,
) -> None:
    dataset = _write_dataset(tmp_path / "validation_from_helper.jsonl")
    training = tmp_path / "training.jsonl"
    row = json.loads(dataset.read_text(encoding="utf-8").splitlines()[0])
    row["observation"][35 * 3 : 37 * 3] = [0, 1, 0, 0, 0, 1]  # distinct legal two-disc board
    training.write_text(json.dumps(row) + "\n", encoding="utf-8")
    payload = write_dataset_provenance(
        dataset,
        {
            "generated_by": "test",
            "training_dataset": str(training),
            "training_dataset_sha256": file_sha256(training),
            "role": "validation",
            "dedupe": True,
            "hash_split": True,
            "held_out": True,
            "partition_schema": "model_inputs.v4",
            "output_examples": 1,
        },
    )

    loaded, errors = load_dataset_provenance(dataset, require=True)

    assert errors == []
    assert loaded is not None
    assert loaded["schema"] == "search_dataset_provenance.v1"
    assert loaded["dataset_sha256"] == file_sha256(dataset)
    assert payload["dataset_sha256"] == loaded["dataset_sha256"]
    assert load_promotion_provenance(dataset, purpose="test")["role"] == "validation"


def test_promotion_provenance_reports_malformed_json(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "malformed_provenance.jsonl")
    Path(f"{dataset}.provenance.json").write_text("{not-json", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid provenance JSON"):
        load_promotion_provenance(dataset, purpose="test")


def test_metric_matrix_rejects_diagnostic_keys_without_flag() -> None:
    with pytest.raises(ValueError, match="unknown scoring model keys"):
        run_metric_matrix(
            MetricMatrixConfig(
                games=("four_in_a_row",),
                models=("rl_tactical_guarded",),
                include_diagnostics=False,
            )
        )


def test_score_explainer_classifies_tiny_scorecard_integrity() -> None:
    explanation = explain_score_payload(_tiny_scorecard())
    classification = explanation["classification"]
    assert classification["promotion_evidence"] is False
    assert classification["integrity_metadata"]["promotion_eligible"] is False
    assert "clean_game_rate" in classification["validation_metrics"]
    assert any("tiny" in item for item in classification["non_promotion_evidence"])


def test_score_explainer_classifies_rl_checkpoint_gates() -> None:
    payload = {
        "checkpoint_dir": "checkpoints",
        "promotion_passed": False,
        "gates": [
            {
                "name": "promotion_eligible_profile",
                "passed": False,
                "value": 0.0,
                "threshold": 1.0,
            },
            {
                "name": "policy_top1",
                "passed": True,
                "value": 0.8,
                "threshold": 0.75,
            },
        ],
        "components": {
            "policy_top1": 0.8,
            "value_mae": 0.1,
            "avg_play_reward": 0.5,
        },
        "dataset_provenance": None,
        "scorecard": _tiny_scorecard(),
    }
    explanation = explain_score_payload(payload)
    classification = explanation["classification"]
    assert explanation["input_type"] == "rl_checkpoint_score"
    assert classification["promotion_evidence"] is False
    assert "policy_top1" in classification["validation_metrics"]
    assert "dataset provenance is missing" in classification["non_promotion_evidence"]
    assert "promotion_eligible_profile" in explanation["field_classes"]["hard_gate"]


def test_score_explainer_rejects_missing_hard_gate_evidence() -> None:
    payload = {
        "game": "four_in_a_row",
        "candidate": "heuristic",
        "suite": "promotion",
        "profile": "default",
        "seed": 1,
        "opponents": [],
        "metadata": {
            "integrity": {
                "strict": True,
                "promotion_eligible": True,
            }
        },
    }

    classification = explain_score_payload(payload)["classification"]

    assert classification["promotion_evidence"] is False
    assert "hard promotion gates are missing" in classification["non_promotion_evidence"]


def _write_dataset(path: Path) -> Path:
    example = SearchDataExample(
        game="4 in a Row",
        teacher="smoke",
        player_id=0,
        turn=0,
        observation=[1.0, 0.0, 0.0] * 42 + [1.0, 0.0, 0.0, 0.0],
        legal_mask=[1, 1, 1, 1, 1, 1, 1],
        policy_target=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        value_target=0.5,
        selected_action=3,
        metadata={
            "teacher_label_integrity": "belief_required_or_perfect_information",
            "target_source": "action_values",
            "tags": ["tactical", "value_spread"],
        },
        action_values=[-0.2, 0.0, 0.1, 0.9, None, -0.1, -0.4],
        sample_weight=1.5,
    )
    path.write_text(json.dumps(asdict(example)) + "\n", encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tiny_scorecard() -> dict[str, object]:
    return {
        "game": "four_in_a_row",
        "candidate": "heuristic",
        "suite": "smoke",
        "profile": "tiny",
        "seed": 1,
        "num_players": 2,
        "total_games": 1,
        "wins": 1,
        "losses": 0,
        "draws": 0,
        "avg_reward": 1.0,
        "avg_rank": 1.0,
        "top_reward_rate": 1.0,
        "clean_game_rate": 1.0,
        "avg_decision_ms": 1.0,
        "p95_decision_ms": 1.0,
        "reward_per_avg_decision_ms": 1.0,
        "gates": [{"name": "clean_game_rate", "passed": True}],
        "opponents": [],
        "metadata": {
            "integrity": {
                "strict": True,
                "strict_reproducible": True,
                "fair_wrapping": True,
                "profile": "tiny",
                "promotion_eligible": False,
            }
        },
    }
