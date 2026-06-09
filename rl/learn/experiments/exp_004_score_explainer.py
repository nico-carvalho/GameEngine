"""Experiment 4: explain canonical scorecard and RL checkpoint JSON fields."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ScoreExplainerConfig:
    score_json_path: str
    output_path: str | None = None


VALIDATION_METRIC_KEYS = {
    "avg_reward",
    "avg_rank",
    "top_reward_rate",
    "clean_game_rate",
    "avg_decision_ms",
    "p95_decision_ms",
    "reward_per_avg_decision_ms",
    "wins",
    "losses",
    "draws",
    "tactical_accuracy",
    "tactical_holdout_accuracy",
    "policy_top1",
    "policy_top3",
    "policy_cross_entropy",
    "policy_kl",
    "value_mae",
    "avg_play_reward",
}
TRAINING_DIAGNOSTIC_KEYS = {
    "episodes",
    "updates",
    "avg_loss",
    "avg_value_player0",
    "history",
    "games_trained",
    "unique_states_seen",
}


def run(config: ScoreExplainerConfig) -> dict[str, Any]:
    payload = json.loads(Path(config.score_json_path).read_text(encoding="utf-8"))
    report = explain_score_payload(payload)
    if config.output_path is not None:
        path = Path(config.output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def explain_score_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Classify score JSON fields for course readers."""

    if "scorecards" in payload:
        return {
            "experiment": "exp_004_score_explainer",
            "input_type": "scorecard_collection",
            "items": [explain_score_payload(item) for item in payload["scorecards"]],
        }

    scorecard, input_type = _extract_scorecard(payload)
    integrity = _scorecard_integrity(scorecard)
    hard_gates = _hard_gates(payload, scorecard)
    validation_metrics = _validation_metrics(payload, scorecard)
    training_diagnostics = _training_diagnostics(payload)
    non_promotion_evidence = _non_promotion_evidence(
        payload,
        scorecard,
        integrity,
        hard_gates,
    )
    hard_gates_pass = _hard_gate_evidence_passed(payload, hard_gates)
    promotion_evidence = (
        bool(integrity.get("promotion_eligible", False))
        and hard_gates_pass
        and not non_promotion_evidence
    )

    return {
        "experiment": "exp_004_score_explainer",
        "input_type": input_type,
        "classification": {
            "training_diagnostics": training_diagnostics,
            "validation_metrics": validation_metrics,
            "integrity_metadata": integrity,
            "hard_gates": hard_gates,
            "non_promotion_evidence": non_promotion_evidence,
            "promotion_evidence": promotion_evidence,
        },
        "field_classes": {
            "training_diagnostic": sorted(training_diagnostics),
            "validation_metric": sorted(validation_metrics),
            "integrity_metadata": sorted(integrity),
            "hard_gate": [str(gate.get("name", "unnamed")) for gate in hard_gates],
            "non_promotion_evidence": non_promotion_evidence,
        },
        "notes": _notes(input_type, integrity, non_promotion_evidence),
    }


def _extract_scorecard(payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(payload.get("scorecard"), dict):
        return payload["scorecard"], "rl_checkpoint_score"
    if "candidate" in payload and "opponents" in payload and "metadata" in payload:
        return payload, "scorecard"
    return {}, "unknown"


def _scorecard_integrity(scorecard: dict[str, Any]) -> dict[str, Any]:
    metadata = scorecard.get("metadata", {}) if isinstance(scorecard, dict) else {}
    integrity = metadata.get("integrity", {}) if isinstance(metadata, dict) else {}
    return dict(integrity) if isinstance(integrity, dict) else {}


def _hard_gates(
    payload: dict[str, Any],
    scorecard: dict[str, Any],
) -> list[dict[str, Any]]:
    gates: list[dict[str, Any]] = []
    if isinstance(payload.get("gates"), list):
        gates.extend(gate for gate in payload["gates"] if isinstance(gate, dict))
    if isinstance(scorecard.get("gates"), list):
        gates.extend(gate for gate in scorecard["gates"] if isinstance(gate, dict))
    return gates


def _hard_gate_evidence_passed(
    payload: dict[str, Any],
    hard_gates: list[dict[str, Any]],
) -> bool:
    promotion_passed = payload.get("promotion_passed")
    if isinstance(promotion_passed, bool):
        return promotion_passed
    return bool(hard_gates) and all(
        bool(gate.get("passed", False))
        for gate in hard_gates
    )


def _validation_metrics(
    payload: dict[str, Any],
    scorecard: dict[str, Any],
) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    components = payload.get("components", {})
    if isinstance(components, dict):
        for key, value in components.items():
            if key in VALIDATION_METRIC_KEYS:
                metrics[key] = value
    for key, value in scorecard.items():
        if key in VALIDATION_METRIC_KEYS:
            metrics[key] = value
    return metrics


def _training_diagnostics(payload: dict[str, Any]) -> dict[str, Any]:
    diagnostics = {
        key: payload[key]
        for key in TRAINING_DIAGNOSTIC_KEYS
        if key in payload
    }
    metadata = payload.get("metadata", {})
    if isinstance(metadata, dict) and metadata.get("scope") == "learning_ladder":
        diagnostics["learning_ladder_metadata"] = metadata
    return diagnostics


def _non_promotion_evidence(
    payload: dict[str, Any],
    scorecard: dict[str, Any],
    integrity: dict[str, Any],
    hard_gates: list[dict[str, Any]],
) -> list[str]:
    evidence: list[str] = []
    profile = scorecard.get("profile") or payload.get("profile")
    if profile == "tiny":
        evidence.append("profile=tiny is smoke evidence only")
    if integrity.get("promotion_eligible") is False:
        reason = integrity.get("reason") or "scorecard integrity marks promotion_eligible=False"
        evidence.append(str(reason))
    if integrity.get("diagnostic_models_included"):
        evidence.append("diagnostic model keys are included")
    if payload.get("promotion_passed") is False:
        evidence.append("promotion_passed is false")
    if (
        integrity.get("promotion_eligible") is True
        and not hard_gates
        and not isinstance(payload.get("promotion_passed"), bool)
    ):
        evidence.append("hard promotion gates are missing")
    if integrity.get("scope") == "learning_ladder":
        evidence.append("learning-ladder metrics are educational/non-promotion evidence")
    if "scorecard" in payload and payload.get("dataset_provenance") is None:
        evidence.append("dataset provenance is missing")
    return sorted(set(evidence))


def _notes(
    input_type: str,
    integrity: dict[str, Any],
    non_promotion_evidence: list[str],
) -> list[str]:
    notes = [
        "Promotion decisions should use canonical scorecards and hard gates.",
    ]
    if input_type == "rl_checkpoint_score":
        notes.append("RL checkpoint promotion also requires validation dataset provenance.")
    if integrity:
        notes.append("Scorecard metadata.integrity is the source of strictness and eligibility.")
    if non_promotion_evidence:
        notes.append("This payload contains evidence that should not be used for promotion.")
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain scorecard JSON fields.")
    parser.add_argument("--score-json", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                ScoreExplainerConfig(
                    score_json_path=args.score_json,
                    output_path=args.output,
                )
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
