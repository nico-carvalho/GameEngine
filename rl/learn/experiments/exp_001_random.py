"""Experiment 0/1: stable 4IR baselines."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from games.four_in_a_row.game import FourInARowGame
from rl.learn.common.baselines import BASELINE_KEYS, make_baseline_agent
from rl.learn.common.metrics import (
    HeadToHeadResult,
    evaluate_head_to_head,
    with_learning_ladder_integrity,
)


@dataclass(frozen=True)
class BaselineExperimentConfig:
    rows: int = 6
    cols: int = 7
    connect: int = 4
    games_per_pair: int = 4
    opponent_key: str = "random"
    seed: int | None = None
    output_path: str | None = None


def run_baselines(config: BaselineExperimentConfig | None = None) -> dict[str, Any]:
    cfg = config or BaselineExperimentConfig()

    def game_factory() -> FourInARowGame:
        return FourInARowGame(rows=cfg.rows, cols=cfg.cols, connect=cfg.connect, seed=cfg.seed)

    report: dict[str, Any] = {
        "experiment": "exp_001_random",
        "opponent": cfg.opponent_key,
        "games_per_pair": cfg.games_per_pair,
        "metadata": with_learning_ladder_integrity(strict_matches=True),
        "results": {},
    }
    for idx, key in enumerate(BASELINE_KEYS):
        result = evaluate_head_to_head(
            game_factory,
            lambda key=key, idx=idx: make_baseline_agent(
                key,
                game=game_factory(),
                seed=None if cfg.seed is None else cfg.seed + idx,
            ),
            lambda: make_baseline_agent(
                cfg.opponent_key,
                game=game_factory(),
                seed=None if cfg.seed is None else cfg.seed + 10_000,
            ),
            games=cfg.games_per_pair,
            seed=cfg.seed,
        )
        report["results"][key] = _result_payload(result)

    if cfg.output_path is not None:
        path = Path(cfg.output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _result_payload(result: HeadToHeadResult) -> dict[str, Any]:
    payload = asdict(result)
    payload["win_rate"] = result.win_rate
    payload["draw_rate"] = result.draw_rate
    payload["loss_rate"] = result.loss_rate
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4IR baseline ladder checks.")
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cols", type=int, default=7)
    parser.add_argument("--connect", type=int, default=4)
    parser.add_argument("--games-per-pair", type=int, default=4)
    parser.add_argument("--opponent", default="random")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    report = run_baselines(
        BaselineExperimentConfig(
            rows=args.rows,
            cols=args.cols,
            connect=args.connect,
            games_per_pair=args.games_per_pair,
            opponent_key=args.opponent,
            seed=args.seed,
            output_path=args.output,
        )
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
