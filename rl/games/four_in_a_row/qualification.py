"""Composite score for experimental 4IR RL checkpoints."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agents.base import Agent
from agents.defaults import make_tuned_heuristic
from agents.rl_agent import RLAgent
from engine.game import Game
from experiments.scoring import get_scoring_suite, override_suite, score_agent_factories
from experiments.scoring_agents import keyed_agent_factory
from experiments.search_benchmarking import MATRIX_PROFILES
from rl.games.four_in_a_row.evaluation import evaluate_four_in_a_row_checkpoint
from rl.games.four_in_a_row.inference import load_four_in_a_row_state_policy_fn, load_snapshot
from rl.provenance import load_promotion_dataset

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
    validation_examples = None
    if dataset_path is not None and require_dataset_provenance:
        dataset_provenance, validation_examples = load_promotion_dataset(
            dataset_path, purpose="RL promotion scoring"
        )

    checkpoint = Path(checkpoint_dir)
    checkpoint = (
        checkpoint if checkpoint.suffix == ".pt" else checkpoint / "four_in_a_row" / "latest.pt"
    )
    snapshot = load_snapshot(checkpoint)
    evaluation = evaluate_four_in_a_row_checkpoint(
        checkpoint_dir=checkpoint_dir,
        dataset_path=dataset_path,
        use_forced_action=False,
        _snapshot=snapshot,
        _examples=validation_examples,
    )
    policy = load_four_in_a_row_state_policy_fn(_snapshot=snapshot)

    def candidate_factory(game: Game, seed: int) -> Agent:
        return RLAgent(policy_fn=policy, use_tensor=False, label="rl")

    def tuned_factory(game: Game, seed: int) -> Agent:
        return make_tuned_heuristic(game, label="heuristic_tuned")

    search_profile = MATRIX_PROFILES[profile]
    opponents = {
        opponent: tuned_factory
        if opponent == "heuristic_tuned"
        else keyed_agent_factory(opponent, profile=search_profile)
        for _, opponent in DEFAULT_SCORE_PAIRS
    }
    suite = override_suite(
        get_scoring_suite("rl_4ir"),
        opening_suite=opening_suite,
        opening_limit=opening_limit,
        games_per_opponent=games_per_pair,
    )
    scorecard = score_agent_factories(
        game_key="four_in_a_row",
        candidate_label="rl",
        candidate_factory=candidate_factory,
        opponent_factories=opponents,
        suite=suite,
        profile_name=profile,
        seed=seed,
        max_turns=10_000,
        pimc_worlds=1,
        integrity_metadata={
            "requested_profile": asdict(search_profile),
            "candidate_role": "pure_rl_checkpoint",
            "play_selector": "policy_value_lookahead",
            "checkpoint_path": str(checkpoint),
            "diagnostic_models_included": False,
            "diagnostic_models": [],
            "checkpoint_sha256": snapshot.sha256,
            "promotion_eligible": profile == "default"
            and opening_suite == "standard"
            and games_per_pair == 1
            and opening_limit is None,
        },
    )
    gates = _promotion_gates(
        evaluation=evaluation,
        scorecard=scorecard.to_dict(),
        require_policy_metrics=dataset_path is not None,
        dataset_provenance=dataset_provenance,
    )
    validation_keys: set[str] = set()
    lineage_ok = False
    if dataset_path is not None:
        from rl.dataset_split import position_key
        from rl.provenance import (
            learning_schema,
            validate_learning_examples,
            verified_position_groups,
        )

        if dataset_provenance is not None and validation_examples is not None:
            payload = snapshot.payload
            validation_keys = {position_key(example) for example in validation_examples}
            lineage_ok = (
                verified_position_groups(payload) is not None
                and payload.get("actor_inputs_verified") is True
                and bool(payload.get("training_lineage_verified"))
                and bool(payload.get("validation_lineage_verified"))
                and bool(validation_keys)
                and payload.get("training_dataset_sha256")
                == dataset_provenance.get("training_dataset_sha256")
                and _validation_selection_compatible(payload, dataset_provenance, validation_keys)
                and validate_learning_examples(validation_examples, "four_in_a_row")
                and (
                    payload.get("partition_schema") == "model_inputs.v4"
                    and payload.get("learning_schema") == learning_schema("four_in_a_row")
                    and not validation_keys.intersection(payload.get("training_position_keys", []))
                )
            )
    gates.append(
        {
            "name": "independent_final_holdout",
            "passed": evaluation.independent_final_holdout,
            "metrics_version": evaluation.metrics_version,
            "reason": None
            if evaluation.independent_final_holdout
            else "Final evaluation ancestry is unverified",
        }
    )
    gates.append(
        {
            "name": "independent_training_lineage",
            "passed": lineage_ok,
            "reason": None
            if lineage_ok
            else "Validation independence from all training is unverified",
        }
    )
    gates.append(_gate("independent_validation_groups", float(len(validation_keys)), 32))
    promotion_passed = all(gate["passed"] for gate in gates)
    hard_gate_score = 1.0 if promotion_passed else 0.0
    result: dict[str, Any] = {
        "checkpoint_dir": checkpoint_dir,
        "play_selector": "policy_value_lookahead",
        "raw_selector": "policy_only",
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


def _validation_selection_compatible(
    payload: dict[str, Any], provenance: dict[str, Any], keys: set[str]
) -> bool:
    """Allow the declared external validation role, never a partial selection overlap."""
    selected = set(payload.get("validation_position_keys", []))
    if keys.isdisjoint(selected):
        return True
    return bool(
        keys == selected
        and payload.get("validation_dataset_sha256")
        and payload["validation_dataset_sha256"] == provenance.get("dataset_sha256")
    )


def _roster_errors(rows: list[dict[str, Any]]) -> list[str]:
    from games.four_in_a_row.openings import STANDARD_OPENINGS

    expected = {(o.key, o.moves, seat) for o in STANDARD_OPENINGS for seat in (0, 1)}
    errors = []
    if sorted(row["opponent"] for row in rows) != sorted(name for _, name in DEFAULT_SCORE_PAIRS):
        errors.append("missing or duplicate opponent")
    for row in rows:
        games = row.get("games", [])
        actual = {
            (g["opening"], tuple(g["opening_moves"]), g["candidate_seat"])
            for g in games
            if g["score_eligible"]
        }
        if actual != expected or len(games) != len(expected):
            errors.append(
                f"{row['opponent']} requires exact paired roster, missing {sorted(expected - actual)}"
            )
    return errors


def _promotion_gates(
    *,
    evaluation: Any,
    scorecard: dict[str, Any],
    require_policy_metrics: bool,
    dataset_provenance: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    gates: list[dict[str, Any]] = []
    integrity = scorecard.get("metadata", {}).get("integrity", {})
    errors = _roster_errors(scorecard["opponents"])
    from games.four_in_a_row.evaluation import DEFAULT_WEIGHTS

    fingerprints = []
    for opponent in scorecard["opponents"]:
        if opponent["opponent"] not in {"heuristic", "heuristic_tuned"}:
            continue
        configs = opponent.get("effective_configuration", {}).get("opponents", [])
        if configs:
            descriptor = configs[0]["heuristic_configuration"]
            weights = (
                descriptor["weights"] if descriptor["weights"] is not None else DEFAULT_WEIGHTS
            )
            fingerprints.append({k: float(v) for k, v in weights.items()})
    if len(fingerprints) != 2 or fingerprints[0] == fingerprints[1]:
        errors.append("missing or duplicate effective heuristic opponents")
    gates.append(
        {
            "name": "complete_opponent_opening_roster",
            "passed": not errors,
            "reason": "; ".join(errors) or None,
        }
    )
    gates.append(
        {
            "name": "promotion_eligible_profile",
            "passed": bool(integrity.get("promotion_eligible", False)),
            "value": 1.0 if integrity.get("promotion_eligible", False) else 0.0,
            "threshold": 1.0,
            "reason": None
            if integrity.get("promotion_eligible", False)
            else "requires the full standard roster at default budget",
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
