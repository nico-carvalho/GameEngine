"""Evaluation helpers for 4 in a Row RL checkpoints."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from agents.rl_agent import RLAgent, TacticalGuardedRLAgent
from games.four_in_a_row.game import FourInARowGame
from rl.four_in_a_row_cnn import (
    load_four_in_a_row_policy_fn,
    load_four_in_a_row_policy_value_fn,
    load_four_in_a_row_state_policy_fn,
)
from rl.four_in_a_row_data import generate_tactical_search_examples
from rl.search_data import read_search_data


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
    dataset_examples: int = 0
    tag_metrics: dict[str, dict[str, float]] | None = None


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
) -> RLEvalReport:
    game = FourInARowGame()
    path = Path(checkpoint_dir)
    if path.suffix == ".pt":
        policy = load_four_in_a_row_policy_fn(checkpoint_path=path)
        policy_value = load_four_in_a_row_policy_value_fn(checkpoint_path=path)
        state_policy = load_four_in_a_row_state_policy_fn(checkpoint_path=path)
    else:
        policy = load_four_in_a_row_policy_fn(checkpoint_dir=checkpoint_dir)
        policy_value = load_four_in_a_row_policy_value_fn(checkpoint_dir=checkpoint_dir)
        state_policy = load_four_in_a_row_state_policy_fn(checkpoint_dir=checkpoint_dir)
    agent: RLAgent | TacticalGuardedRLAgent = RLAgent(
        policy_fn=state_policy,
        use_tensor=False,
        label="RL eval",
    )
    if use_forced_action:
        agent = TacticalGuardedRLAgent(agent)

    tactical_passed = 0
    for probe in DEFAULT_TACTICAL_PROBES:
        state = game.initial_state()
        for action in probe.moves:
            game.apply_action(state, action)
        if agent.select_action(game, state) == probe.expected:
            tactical_passed += 1

    holdout_accuracy = None
    holdout_total = 0
    if tactical_holdout_examples > 0:
        holdout = generate_tactical_search_examples(
            count=tactical_holdout_examples,
            seed=0,
        )
        holdout_total = len(holdout)
        if holdout:
            holdout_passed = 0
            for example in holdout:
                action = policy(example.observation, example.legal_mask)
                if action in _topk(example.policy_target, 1):
                    holdout_passed += 1
            holdout_accuracy = holdout_passed / len(holdout)

    policy_top1 = None
    policy_top3 = None
    policy_cross_entropy = None
    policy_kl = None
    value_mae = None
    tag_metrics = None
    dataset_examples = 0
    if dataset_path is not None:
        examples = read_search_data(dataset_path)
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
                action = _argmax(probs)
                target = _argmax(example.policy_target)
                top1_hit = 1.0 if action == target else 0.0
                top3_hit = 1.0 if action in _topk(example.policy_target, 3) else 0.0
                if action == target:
                    top1 += 1
                if top3_hit:
                    top3 += 1
                ce = _cross_entropy(example.policy_target, probs)
                kl = _kl_divergence(example.policy_target, probs)
                value_error = abs(predicted_value - float(example.value_target))
                ce_total += ce
                kl_total += kl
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
                        },
                    )
                    bucket["examples"] += 1.0
                    bucket["policy_top1"] += top1_hit
                    bucket["policy_top3"] += top3_hit
                    bucket["policy_cross_entropy"] += ce
                    bucket["policy_kl"] += kl
                    bucket["value_mae"] += value_error
            policy_top1 = top1 / len(examples)
            policy_top3 = top3 / len(examples)
            policy_cross_entropy = ce_total / len(examples)
            policy_kl = kl_total / len(examples)
            value_mae = value_error_total / len(examples)
            tag_metrics = _finalize_tag_metrics(tag_buckets)

    report = RLEvalReport(
        checkpoint_dir=checkpoint_dir,
        tactical_accuracy=tactical_passed / len(DEFAULT_TACTICAL_PROBES),
        tactical_passed=tactical_passed,
        tactical_total=len(DEFAULT_TACTICAL_PROBES),
        tactical_holdout_accuracy=holdout_accuracy,
        tactical_holdout_examples=holdout_total,
        policy_top1=policy_top1,
        policy_top3=policy_top3,
        policy_cross_entropy=policy_cross_entropy,
        policy_kl=policy_kl,
        value_mae=value_mae,
        dataset_examples=dataset_examples,
        tag_metrics=tag_metrics,
    )
    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report


def _argmax(values: Sequence[float]) -> int:
    return max(range(len(values)), key=lambda idx: values[idx])


def _topk(values: Sequence[float], k: int) -> set[int]:
    return {
        idx for idx, _ in sorted(
            enumerate(values),
            key=lambda item: item[1],
            reverse=True,
        )[:k]
    }


def _cross_entropy(target: Sequence[float], predicted: Sequence[float]) -> float:
    eps = 1e-9
    return -sum(float(t) * math.log(max(eps, float(p))) for t, p in zip(target, predicted))


def _kl_divergence(target: Sequence[float], predicted: Sequence[float]) -> float:
    eps = 1e-9
    total = 0.0
    for t, p in zip(target, predicted):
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
            "value_mae": values["value_mae"] / count,
        }
    return out
