"""Local, opt-in Solitaire AlphaBeta diagnostics (contains hidden state)."""

import argparse
import json
from pathlib import Path

from experiments.solitaire_diagnostics import diagnose_solitaire, replay_decision


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--pimc-worlds", type=int, default=1)
    parser.add_argument("--alphabeta-time-limit-sec", type=float)
    parser.add_argument("--max-decisions", type=int, default=1000)
    parser.add_argument("--max-run-sec", type=float, default=120)
    parser.add_argument("--capture-turn", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--rules-variant", choices=["classic_klondike", "legacy_any_rank"])
    args = parser.parse_args()
    if args.replay:
        result = replay_decision(
            args.replay,
            time_limit_sec=args.alphabeta_time_limit_sec,
            rules_variant=args.rules_variant,
        )
    else:
        if args.output_dir is None:
            parser.error("--output-dir is required for a new diagnostic")
        try:
            result = diagnose_solitaire(
                output_dir=args.output_dir,
                seed=args.seed,
                pimc_worlds=args.pimc_worlds,
                alphabeta_time_limit_sec=args.alphabeta_time_limit_sec,
                max_decisions=args.max_decisions,
                max_run_sec=args.max_run_sec,
                capture_turn=args.capture_turn,
                rules_variant=args.rules_variant or "classic_klondike",
            )
        except ValueError as exc:
            parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    if result.get("status") in {"error", "interrupted"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
