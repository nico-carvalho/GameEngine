"""Composite score for experimental 4IR RL checkpoints."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from experiments.scoring import score_agent_keys
from rl.four_in_a_row_eval import evaluate_four_in_a_row_checkpoint
from rl.provenance import load_promotion_provenance

DEFAULT_SCORE_PAIRS: tuple[tuple[str, str], ...] = (
    ("rl", "heuristic"),
    ("rl", "heuristic_tuned"),
    ("rl", "mcts_trunc_8_fast"),
    ("rl", "alphabeta"),
)

DEFAULT_PROMOTION_THRESHOLDS: dict[str, float] = {
    "tactical_accuracy": 1.0,
    "tactical_holdout_accuracy": 1.0,
    "policy_top1": 0.75,
    "policy_top3": 0.95,
    "heuristic": 0.50,
    "heuristic_tuned": 0.50,
    "mcts_trunc_8_fast": 0.50,
    "alphabeta": 0.50,
}


def score_four_in_a_row_checkpoint(
    *,
    checkpoint_dir: str,
    dataset_path: str | None,
    opening_suite: str = "standard",
    opening_limit: int | None = None,
    profile: str = "default",
    games_per_pair: int = 1,
    seed: int = 0,
    output_json: str | None = None,
    require_dataset_provenance: bool = True,
) -> dict[str, Any]:
    """Return a composite pure-RL score plus raw benchmark details."""

    dataset_provenance = None
    if dataset_path is not None and require_dataset_provenance:
        dataset_provenance = _load_and_validate_dataset_provenance(dataset_path)

    evaluation = evaluate_four_in_a_row_checkpoint(
        checkpoint_dir=checkpoint_dir,
        dataset_path=dataset_path,
        use_forced_action=False,
    )
    scorecard = score_agent_keys(
        game_key="four_in_a_row",
        candidate_key="rl",
        opponent_keys=[opponent for _, opponent in DEFAULT_SCORE_PAIRS],
        suite_name="rl_4ir",
        profile_name=profile,
        seed=seed,
        max_turns=10_000,
        pimc_worlds=1,
        rl_checkpoint_dir=checkpoint_dir,
        opening_suite=opening_suite,
        opening_limit=opening_limit,
        games_per_opponent=games_per_pair,
    )
    gates = _promotion_gates(
        evaluation=evaluation,
        scorecard=scorecard.to_dict(),
        require_policy_metrics=dataset_path is not None,
        dataset_provenance=dataset_provenance,
    )
    promotion_passed = all(gate["passed"] for gate in gates)
    hard_gate_score = 1.0 if promotion_passed else 0.0
    result: dict[str, Any] = {
        "checkpoint_dir": checkpoint_dir,
        "score": scorecard.avg_reward,
        "hard_gate_score": hard_gate_score,
        "promotion_passed": promotion_passed,
        "gates": gates,
        "components": {
            "tactical_accuracy": evaluation.tactical_accuracy,
            "tactical_holdout_accuracy": evaluation.tactical_holdout_accuracy,
            "policy_top1": evaluation.policy_top1,
            "policy_top3": evaluation.policy_top3,
            "policy_cross_entropy": evaluation.policy_cross_entropy,
            "policy_kl": evaluation.policy_kl,
            "value_mae": evaluation.value_mae,
            "avg_play_reward": scorecard.avg_reward,
            "avg_rank": scorecard.avg_rank,
            "top_reward_rate": scorecard.top_reward_rate,
            "clean_game_rate": scorecard.clean_game_rate,
            "avg_decision_ms": scorecard.avg_decision_ms,
            "p95_decision_ms": scorecard.p95_decision_ms,
        },
        "thresholds": DEFAULT_PROMOTION_THRESHOLDS,
        "evaluation": asdict(evaluation),
        "dataset_provenance": dataset_provenance,
        "scorecard": scorecard.to_dict(),
        "opening_suite": opening_suite,
        "opening_limit": opening_limit,
        "profile": profile,
        "pairs": scorecard.to_dict()["opponents"],
    }
    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _promotion_gates(
    *,
    evaluation: Any,
    scorecard: dict[str, Any],
    require_policy_metrics: bool,
    dataset_provenance: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    gates: list[dict[str, Any]] = []
    integrity = scorecard.get("metadata", {}).get("integrity", {})
    gates.append(
        {
            "name": "promotion_eligible_profile",
            "passed": bool(integrity.get("promotion_eligible", False)),
            "value": 1.0 if integrity.get("promotion_eligible", False) else 0.0,
            "threshold": 1.0,
            "reason": None
            if integrity.get("promotion_eligible", False)
            else "tiny profiles and diagnostic models are not promotion evidence",
        }
    )
    gates.append(
        _gate(
            "tactical_accuracy",
            evaluation.tactical_accuracy,
            DEFAULT_PROMOTION_THRESHOLDS["tactical_accuracy"],
        )
    )
    if evaluation.tactical_holdout_accuracy is not None:
        gates.append(
            _gate(
                "tactical_holdout_accuracy",
                evaluation.tactical_holdout_accuracy,
                DEFAULT_PROMOTION_THRESHOLDS["tactical_holdout_accuracy"],
            )
        )
    if require_policy_metrics:
        gates.append(
            _gate(
                "policy_top1",
                evaluation.policy_top1,
                DEFAULT_PROMOTION_THRESHOLDS["policy_top1"],
            )
        )
        gates.append(
            _gate(
                "policy_top3",
                evaluation.policy_top3,
                DEFAULT_PROMOTION_THRESHOLDS["policy_top3"],
            )
        )
        gates.append(
            {
                "name": "dataset_provenance",
                "passed": dataset_provenance is not None,
                "value": 1.0 if dataset_provenance is not None else 0.0,
                "threshold": 1.0,
            }
        )
    else:
        gates.append(
            {
                "name": "policy_metrics",
                "passed": False,
                "value": None,
                "threshold": None,
                "reason": "dataset is required for promotion scoring",
            }
        )

    gates.append(
        _gate(
            "clean_game_rate",
            float(scorecard["clean_game_rate"]),
            1.0,
        )
    )
    for row in scorecard["opponents"]:
        opponent = str(row["opponent"])
        if opponent not in DEFAULT_PROMOTION_THRESHOLDS:
            continue
        gates.append(
            _gate(
                f"play_reward_vs_{opponent}",
                float(row["avg_reward"]),
                DEFAULT_PROMOTION_THRESHOLDS[opponent],
            )
        )
    return gates


def _gate(name: str, value: float | None, threshold: float) -> dict[str, Any]:
    passed = value is not None and value >= threshold
    return {
        "name": name,
        "passed": passed,
        "value": value,
        "threshold": threshold,
    }


def _load_and_validate_dataset_provenance(dataset_path: str) -> dict[str, Any]:
    return load_promotion_provenance(dataset_path, purpose="RL promotion scoring")
