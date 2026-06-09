"""Experiment 2: evaluate model keys with canonical scorecards."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.defaults import VALID_AGENT_KEYS
from experiments.scoring import score_agent_keys
from experiments.scoring_suites import SCORING_SUITES
from experiments.search_benchmarking import (
    DIAGNOSTIC_SEARCH_MODEL_KEYS,
    MATRIX_MODEL_KEYS,
    MATRIX_PROFILES,
)
from games.registry import get_game_keys
from rl.learn.common.game_metrics import metric_profile_for_game


DIAGNOSTIC_MODEL_KEYS = frozenset(DIAGNOSTIC_SEARCH_MODEL_KEYS) | {"rl_forced"}
VALID_SCORE_MODEL_KEYS = frozenset(MATRIX_MODEL_KEYS) | frozenset(VALID_AGENT_KEYS)


@dataclass(frozen=True)
class MetricMatrixConfig:
    games: tuple[str, ...] = ("four_in_a_row",)
    models: tuple[str, ...] = ("heuristic",)
    suite: str = "smoke"
    profile: str = "tiny"
    seed: int = 0
    output_path: str | None = None
    include_diagnostics: bool = False
    max_turns: int = 10_000


def run(config: MetricMatrixConfig | None = None) -> dict[str, Any]:
    """Score each game/model pair through the canonical scoring framework."""

    cfg = config or MetricMatrixConfig()
    _validate_config(cfg)
    scorecards = []
    for game_index, game_key in enumerate(cfg.games):
        for model_index, model_key in enumerate(cfg.models):
            card = score_agent_keys(
                game_key=game_key,
                candidate_key=model_key,
                suite_name=cfg.suite,
                profile_name=cfg.profile,
                seed=cfg.seed + game_index * 100_000 + model_index * 1_000,
                max_turns=cfg.max_turns,
            )
            scorecards.append(card.to_dict())

    report = {
        "experiment": "exp_002_metric_matrix",
        "metadata": {
            "uses_canonical_scorecards": True,
            "scorecard_schema": "experiments.scoring_types.Scorecard",
            "profile": cfg.profile,
            "tiny_is_smoke_non_promotion": cfg.profile == "tiny",
            "diagnostics_included": cfg.include_diagnostics,
            "metric_profiles": {
                game_key: metric_profile_for_game(game_key).recommended_score_command
                for game_key in cfg.games
            },
        },
        "scorecards": scorecards,
    }
    if cfg.output_path is not None:
        path = Path(cfg.output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _validate_config(config: MetricMatrixConfig) -> None:
    if not config.games:
        raise ValueError("games must not be empty")
    if not config.models:
        raise ValueError("models must not be empty")
    known_games = set(get_game_keys())
    unknown_games = sorted(set(config.games) - known_games)
    if unknown_games:
        raise ValueError(f"unknown game keys: {', '.join(unknown_games)}")
    unknown_models = sorted(set(config.models) - VALID_SCORE_MODEL_KEYS)
    if unknown_models:
        raise ValueError(f"unknown scoring model keys: {', '.join(unknown_models)}")
    if config.suite not in SCORING_SUITES:
        known = ", ".join(sorted(SCORING_SUITES))
        raise ValueError(f"unknown scoring suite {config.suite!r}; known: {known}")
    if config.profile not in MATRIX_PROFILES:
        known = ", ".join(sorted(MATRIX_PROFILES))
        raise ValueError(f"unknown scoring profile {config.profile!r}; known: {known}")
    diagnostics = sorted(set(config.models) & DIAGNOSTIC_MODEL_KEYS)
    if diagnostics and not config.include_diagnostics:
        raise ValueError(
            "diagnostic model keys require --include-diagnostics: "
            + ", ".join(diagnostics)
        )
    if config.max_turns < 1:
        raise ValueError("max_turns must be >= 1")


def _parse_csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run canonical scorecards for course metrics.")
    parser.add_argument("--games", default="four_in_a_row")
    parser.add_argument("--models", default="heuristic")
    parser.add_argument("--suite", default="smoke", choices=sorted(SCORING_SUITES))
    parser.add_argument("--profile", default="tiny", choices=sorted(MATRIX_PROFILES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None)
    parser.add_argument("--include-diagnostics", action="store_true")
    parser.add_argument("--max-turns", type=int, default=10_000)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                MetricMatrixConfig(
                    games=_parse_csv(args.games),
                    models=_parse_csv(args.models),
                    suite=args.suite,
                    profile=args.profile,
                    seed=args.seed,
                    output_path=args.output,
                    include_diagnostics=args.include_diagnostics,
                    max_turns=args.max_turns,
                )
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
