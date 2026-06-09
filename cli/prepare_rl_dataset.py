"""Merge, shuffle, and split search-data JSONL files for RL training."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict, replace
from pathlib import Path

from rl.four_in_a_row_data import search_example_with_tactical_policy_target
from rl.provenance import write_dataset_provenance
from rl.search_data import SearchDataExample, read_search_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare RL search-data datasets")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--train-out", required=True)
    parser.add_argument("--val-out", default=None)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument(
        "--dedupe",
        action="store_true",
        help="Keep only one example per exact observation/legal-mask/player hash.",
    )
    parser.add_argument(
        "--hash-split",
        action="store_true",
        help="Split train/validation by example hash instead of shuffled rows.",
    )
    parser.add_argument(
        "--policy-temperature",
        type=float,
        default=None,
        help=(
            "Rebuild policy_target from stored action_values at this temperature. "
            "Useful for sharpening AlphaBeta value-derived policies without "
            "regenerating search."
        ),
    )
    parser.add_argument(
        "--tactical-targets",
        action="store_true",
        help=(
            "Bake deterministic 4IR tactical policy targets into the JSONL before "
            "splitting, so train/validation/scoring use the same targets."
        ),
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    examples: list[SearchDataExample] = []
    for path in args.inputs:
        examples.extend(read_search_data(path))
    if not examples:
        raise ValueError("No examples loaded")

    if args.policy_temperature is not None:
        examples = [
            _retarget_policy_from_action_values(ex, temperature=args.policy_temperature)
            for ex in examples
        ]
    if args.tactical_targets:
        examples = [search_example_with_tactical_policy_target(ex) for ex in examples]

    original_count = len(examples)
    if args.dedupe:
        examples = _dedupe_examples(examples)

    rng = random.Random(args.seed)
    val_count = 0
    if args.val_out is not None and args.hash_split:
        train, validation = _hash_split_examples(
            examples,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )
        val_count = len(validation)
    else:
        rng.shuffle(examples)
        if args.val_out is not None:
            val_count = max(1, int(len(examples) * max(0.0, min(0.9, args.val_fraction))))
        validation = examples[:val_count]
        train = examples[val_count:]

    _write_jsonl(args.train_out, train)
    _write_provenance(
        args.train_out,
        role="train",
        args=args,
        original_count=original_count,
        prepared_count=len(examples),
        output_count=len(train),
        held_out=False,
    )
    if args.val_out is not None:
        _write_jsonl(args.val_out, validation)
        _write_provenance(
            args.val_out,
            role="validation",
            args=args,
            original_count=original_count,
            prepared_count=len(examples),
            output_count=len(validation),
            held_out=args.hash_split,
        )

    print("\nRL dataset")
    print(f"Inputs: {len(args.inputs)}")
    if args.dedupe:
        print(f"Deduped examples: {original_count} -> {len(examples)}")
    if args.policy_temperature is not None:
        print(f"Policy temperature: {args.policy_temperature}")
    if args.tactical_targets:
        print("Tactical targets: baked")
    print(f"Split mode: {'hash' if args.hash_split else 'shuffle'}")
    print(f"Train examples: {len(train)} -> {args.train_out}")
    if args.val_out is not None:
        print(f"Validation examples: {len(validation)} -> {args.val_out}")


def _write_jsonl(path: str | Path, examples: list[SearchDataExample]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(asdict(example), separators=(",", ":")) + "\n")


def _write_provenance(
    path: str | Path,
    *,
    role: str,
    args: argparse.Namespace,
    original_count: int,
    prepared_count: int,
    output_count: int,
    held_out: bool,
) -> None:
    payload = {
        "generated_by": "cli.prepare_rl_dataset",
        "role": role,
        "inputs": [str(item) for item in args.inputs],
        "original_examples": original_count,
        "prepared_examples": prepared_count,
        "output_examples": output_count,
        "dedupe": bool(args.dedupe),
        "hash_split": bool(args.hash_split),
        "split_mode": "hash" if args.hash_split else "shuffle",
        "held_out": bool(held_out),
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "policy_temperature": args.policy_temperature,
        "tactical_targets": bool(args.tactical_targets),
    }
    write_dataset_provenance(path, payload)


def _example_hash(example: SearchDataExample) -> str:
    payload = {
        "game": example.game,
        "player_id": example.player_id,
        "observation": example.observation,
        "legal_mask": example.legal_mask,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()


def _dedupe_examples(examples: list[SearchDataExample]) -> list[SearchDataExample]:
    seen: set[str] = set()
    out: list[SearchDataExample] = []
    for example in examples:
        key = _example_hash(example)
        if key in seen:
            continue
        seen.add(key)
        out.append(example)
    return out


def _hash_split_examples(
    examples: list[SearchDataExample],
    *,
    val_fraction: float,
    seed: int | None,
) -> tuple[list[SearchDataExample], list[SearchDataExample]]:
    fraction = max(0.0, min(0.9, val_fraction))
    if fraction <= 0.0 or len(examples) < 2:
        return examples, []

    salt = "" if seed is None else str(seed)
    threshold = int(fraction * (2**64 - 1))
    train: list[SearchDataExample] = []
    validation: list[SearchDataExample] = []
    for example in examples:
        digest = hashlib.sha1((salt + _example_hash(example)).encode("utf-8")).hexdigest()
        bucket = int(digest[:16], 16)
        if bucket <= threshold:
            validation.append(example)
        else:
            train.append(example)

    if not validation:
        validation.append(train.pop())
    if not train:
        train.append(validation.pop())
    return train, validation


def _retarget_policy_from_action_values(
    example: SearchDataExample,
    *,
    temperature: float,
) -> SearchDataExample:
    values = example.action_values
    if not values:
        return example
    legal_scores: list[tuple[int, float]] = []
    for action_id, (mask, value) in enumerate(zip(example.legal_mask, values)):
        if not mask or value is None or not math.isfinite(float(value)):
            continue
        legal_scores.append((action_id, float(value)))
    if not legal_scores:
        return example

    temp = max(temperature, 1e-6)
    shift = max(score for _, score in legal_scores)
    weights = [
        (action_id, math.exp((score - shift) / temp))
        for action_id, score in legal_scores
    ]
    total = sum(weight for _, weight in weights)
    if total <= 0.0:
        return example
    policy = [0.0] * len(example.legal_mask)
    for action_id, weight in weights:
        policy[action_id] = weight / total

    metadata = dict(example.metadata)
    metadata["retarget_policy_temperature"] = temperature
    return replace(example, policy_target=policy, metadata=metadata)


if __name__ == "__main__":
    main()
