"""Evaluation helpers for 4 in a Row RL checkpoints."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from agents.rl_agent import RLAgent, TacticalGuardedRLAgent
from games.four_in_a_row.game import FourInARowGame
from rl.dataset_split import position_key
from rl.final_holdout import final_digest, final_examples
from rl.games.four_in_a_row.inference import (
    InferenceSnapshot,
    load_four_in_a_row_policy_fn,
    load_four_in_a_row_policy_value_fn,
    load_four_in_a_row_state_policy_fn,
    load_snapshot,
)
from rl.provenance import learning_schema, validate_learning_examples, verified_position_groups
from rl.search_data import SearchDataExample, read_search_data


@dataclass(frozen=True)
class TacticalProbe:
    name: str
    moves: list[int]
    expected: int


@dataclass(frozen=True)
class RLEvalReport:
    checkpoint_dir: str
    tactical_accuracy: float
    tactical_passed: int
    tactical_total: int
    tactical_holdout_accuracy: float | None = None
    tactical_holdout_examples: int = 0
    policy_top1: float | None = None
    policy_top3: float | None = None
    policy_cross_entropy: float | None = None
    policy_kl: float | None = None
    value_mae: float | None = None
    value_examples: int = 0
    dataset_examples: int = 0
    tag_metrics: dict[str, dict[str, float]] | None = None
    metrics_version: int = 3
    checkpoint_sha256: str | None = None
    raw_holdout_accuracy: float | None = None
    independent_final_holdout: bool = False
    final_holdout_manifest: str | None = None
    raw_selector: str = "policy_only"
    play_selector: str = "policy_value_lookahead"


DEFAULT_TACTICAL_PROBES = (
    TacticalProbe("take_horizontal_win", [0, 6, 1, 6, 2, 5], 3),
    TacticalProbe("block_horizontal_win", [6, 0, 6, 1, 5, 2], 3),
    TacticalProbe("take_center_vertical_win", [3, 2, 3, 2, 3, 1], 3),
    TacticalProbe("block_vertical_win", [0, 3, 1, 3, 2, 3], 3),
)


def evaluate_four_in_a_row_checkpoint(
    *,
    checkpoint_dir: str,
    dataset_path: str | None = None,
    use_forced_action: bool = False,
    output_json: str | None = None,
    tactical_holdout_examples: int = 32,
    _snapshot: InferenceSnapshot | None = None,
    _examples: list[SearchDataExample] | None = None,
) -> RLEvalReport:
    game = FourInARowGame()
    path = Path(checkpoint_dir)
    examples = (
        _examples
        if _examples is not None
        else (read_search_data(dataset_path) if dataset_path is not None else [])
    )
    final_keys = {position_key(example) for example in final_examples()}
    overlap = final_keys.intersection(position_key(ex) for ex in examples)
    if overlap:
        raise ValueError(f"{len(overlap)} validation inputs overlap the frozen final holdout")
    validate_learning_examples(examples, "four_in_a_row")
    from rl.games.four_in_a_row.config import latest_checkpoint_path

    checkpoint_path = path if path.suffix == ".pt" else latest_checkpoint_path(path)
    snapshot = _snapshot or load_snapshot(checkpoint_path)
    checkpoint = snapshot.payload
    for field in ("training_position_keys", "validation_position_keys"):
        keys = checkpoint.get(field)
        if isinstance(keys, list) and any(
            isinstance(key, str) and key in final_keys for key in keys
        ):
            raise ValueError("Final tactical holdout overlaps checkpoint training/selection data")
    independent = (
        checkpoint.get("learning_schema") == learning_schema("four_in_a_row")
        and verified_position_groups(checkpoint) is not None
        and bool(checkpoint.get("training_lineage_verified"))
        and bool(checkpoint.get("validation_lineage_verified"))
        and bool(checkpoint.get("value_supervision_verified"))
        and checkpoint.get("partition_schema") == "model_inputs.v4"
        and checkpoint.get("final_holdout_manifest") == final_digest()
    )
    policy = load_four_in_a_row_policy_fn(_snapshot=snapshot)
    policy_value = load_four_in_a_row_policy_value_fn(_snapshot=snapshot)
    state_policy = load_four_in_a_row_state_policy_fn(_snapshot=snapshot)
    base_agent = RLAgent(
        policy_fn=state_policy,
        use_tensor=False,
        label="RL eval",
    )
    agent: RLAgent | TacticalGuardedRLAgent = (
        TacticalGuardedRLAgent(base_agent) if use_forced_action else base_agent
    )

    tactical_passed = 0
    for probe in DEFAULT_TACTICAL_PROBES:
        state = game.initial_state()
        for action in probe.moves:
            game.apply_action(state, action)
        if agent.select_action(game, state) == probe.expected:
            tactical_passed += 1

    holdout_accuracy = raw_accuracy = None
    holdout_total = 0
    if tactical_holdout_examples > 0:
        holdout = final_examples(tactical_holdout_examples)
        holdout_total = len(holdout)
        if holdout:
            from rl.games.four_in_a_row.encoding import convert_search_example, state_from_planes

            holdout_passed = raw_passed = 0
            for example in holdout:
                raw_passed += int(
                    policy(example.observation, example.legal_mask)
                    in _topk(example.policy_target, 1)
                )
                state = state_from_planes(convert_search_example(example).planes)
                action = agent.select_action(game, state)
                if action in _topk(example.policy_target, 1):
                    holdout_passed += 1
            raw_accuracy = raw_passed / len(holdout)
            holdout_accuracy = holdout_passed / len(holdout)

    policy_top1 = None
    policy_top3 = None
    policy_cross_entropy = None
    policy_kl = None
    value_mae = None
    tag_metrics = None
    value_examples = 0
    dataset_examples = 0
    if dataset_path is not None:
        dataset_examples = len(examples)
        if examples:
            top1 = 0
            top3 = 0
            ce_total = 0.0
            kl_total = 0.0
            value_error_total = 0.0
            tag_buckets: dict[str, dict[str, float]] = {}
            for example in examples:
                probs, predicted_value = policy_value(
                    example.observation,
                    example.legal_mask,
                )
                action = next(iter(_topk(probs, 1, example.legal_mask)))
                target = _argmax(example.policy_target)
                top1_hit = 1.0 if action == target else 0.0
                top3_hit = 1.0 if target in _topk(probs, 3, example.legal_mask) else 0.0
                if action == target:
                    top1 += 1
                if top3_hit:
                    top3 += 1
                ce = _cross_entropy(example.policy_target, probs)
                kl = _kl_divergence(example.policy_target, probs)
                value_error = abs(predicted_value - float(example.value_target))
                ce_total += ce
                kl_total += kl
                supervised = example.metadata.get("value_source") in {
                    "terminal",
                    "search_bootstrap",
                }
                if supervised:
                    value_examples += 1
                    value_error_total += value_error
                tags = example.metadata.get("tags") or ["untagged"]
                for tag in tags:
                    bucket = tag_buckets.setdefault(
                        str(tag),
                        {
                            "examples": 0.0,
                            "policy_top1": 0.0,
                            "policy_top3": 0.0,
                            "policy_cross_entropy": 0.0,
                            "policy_kl": 0.0,
                            "value_mae": 0.0,
                            "value_examples": 0.0,
                        },
                    )
                    bucket["examples"] += 1.0
                    bucket["policy_top1"] += top1_hit
                    bucket["policy_top3"] += top3_hit
                    bucket["policy_cross_entropy"] += ce
                    bucket["policy_kl"] += kl
                    if supervised:
                        bucket["value_examples"] += 1
                        bucket["value_mae"] += value_error
            policy_top1 = top1 / len(examples)
            policy_top3 = top3 / len(examples)
            policy_cross_entropy = ce_total / len(examples)
            policy_kl = kl_total / len(examples)
            value_mae = value_error_total / value_examples if value_examples else None
            tag_metrics = _finalize_tag_metrics(tag_buckets)

    report = RLEvalReport(
        checkpoint_dir=checkpoint_dir,
        tactical_accuracy=tactical_passed / len(DEFAULT_TACTICAL_PROBES),
        tactical_passed=tactical_passed,
        tactical_total=len(DEFAULT_TACTICAL_PROBES),
        tactical_holdout_accuracy=holdout_accuracy,
        raw_holdout_accuracy=raw_accuracy,
        checkpoint_sha256=snapshot.sha256,
        play_selector="guarded_policy_value_lookahead"
        if use_forced_action
        else "policy_value_lookahead",
        tactical_holdout_examples=holdout_total,
        policy_top1=policy_top1,
        policy_top3=policy_top3,
        policy_cross_entropy=policy_cross_entropy,
        policy_kl=policy_kl,
        value_mae=value_mae,
        value_examples=value_examples,
        dataset_examples=dataset_examples,
        tag_metrics=tag_metrics,
        independent_final_holdout=independent,
        final_holdout_manifest=final_digest(),
    )
    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report


def _argmax(values: Sequence[float]) -> int:
    return max(range(len(values)), key=lambda idx: values[idx])


def _topk(values: Sequence[float], k: int, legal_mask: Sequence[int] | None = None) -> set[int]:
    """Rank legal actions by value; equal values choose the lower action ID."""
    return {
        idx
        for idx, _ in sorted(
            (
                (idx, value)
                for idx, value in enumerate(values)
                if legal_mask is None or legal_mask[idx]
            ),
            key=lambda item: item[1],
            reverse=True,
        )[:k]
    }


def _cross_entropy(target: Sequence[float], predicted: Sequence[float]) -> float:
    eps = 1e-9
    return -sum(
        float(t) * math.log(max(eps, float(p))) for t, p in zip(target, predicted, strict=False)
    )


def _kl_divergence(target: Sequence[float], predicted: Sequence[float]) -> float:
    eps = 1e-9
    total = 0.0
    for t, p in zip(target, predicted, strict=False):
        tv = float(t)
        if tv <= 0.0:
            continue
        total += tv * (math.log(max(eps, tv)) - math.log(max(eps, float(p))))
    return total


def _finalize_tag_metrics(
    buckets: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for tag, values in buckets.items():
        count = max(1.0, values["examples"])
        out[tag] = {
            "examples": values["examples"],
            "policy_top1": values["policy_top1"] / count,
            "policy_top3": values["policy_top3"] / count,
            "policy_cross_entropy": values["policy_cross_entropy"] / count,
            "policy_kl": values["policy_kl"] / count,
            "value_examples": values["value_examples"],
            **(
                {"value_mae": values["value_mae"] / values["value_examples"]}
                if values["value_examples"]
                else {}
            ),
        }
    return out
