"""Experiment 8: confidence-weighted search-supervised dataset preparation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Any

from rl.learn.common.metrics import with_learning_ladder_integrity
from rl.learn.imitation.policy_imitation import (
    ConfidenceWeightingConfig,
    write_confidence_weighted_dataset,
)


@dataclass(frozen=True)
class ConfidenceWeightedExperimentConfig:
    source_path: str
    output_path: str
    weighting: ConfidenceWeightingConfig = ConfidenceWeightingConfig()


def run(config: ConfidenceWeightedExperimentConfig) -> dict[str, Any]:
    examples = write_confidence_weighted_dataset(
        config.source_path,
        config.output_path,
        config.weighting,
    )
    return {
        "experiment": "exp_035_confidence_weighted",
        "examples": examples,
        "source_path": config.source_path,
        "output_path": config.output_path,
        "weighting": asdict(config.weighting),
        "metadata": with_learning_ladder_integrity(
            {
                "promotion_scoring_command": (
                    "python -m cli.score_rl_checkpoint --profile default "
                    "--dataset <validation.jsonl>"
                )
            },
            strict_matches=False,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create confidence-weighted 4IR search data.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-weight", type=float, default=0.25)
    parser.add_argument("--max-weight", type=float, default=2.0)
    parser.add_argument("--low-spread", type=float, default=0.15)
    parser.add_argument("--high-spread", type=float, default=1.0)
    args = parser.parse_args()
    report = run(
        ConfidenceWeightedExperimentConfig(
            source_path=args.dataset,
            output_path=args.output,
            weighting=ConfidenceWeightingConfig(
                min_weight=args.min_weight,
                max_weight=args.max_weight,
                low_spread=args.low_spread,
                high_spread=args.high_spread,
            ),
        )
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
