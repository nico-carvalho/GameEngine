"""Score an experimental RL checkpoint against fixed 4IR gates."""

from __future__ import annotations

import argparse

from games.registry import get_game_spec
from rl.registry import get_learner, learning_games


def main() -> None:
    parser = argparse.ArgumentParser(description="Score an RL checkpoint")
    parser.add_argument("--game", choices=learning_games("promotion"), default="four_in_a_row")
    parser.add_argument(
        "--checkpoint-dir",
        required=True,
        help="Checkpoint base directory, or a direct four_in_a_row/*.pt file.",
    )
    parser.add_argument("--dataset", default=None, help="Optional validation JSONL.")
    parser.add_argument("--opening-suite", default="standard")
    parser.add_argument("--opening-limit", type=int, default=None)
    parser.add_argument("--profile", choices=["tiny", "default", "strong"], default="default")
    parser.add_argument("--games-per-pair", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()
    operation = get_learner(args.game).promotion
    if operation is None:
        parser.error("Unsupported qualification")

    result = operation(
        checkpoint_dir=args.checkpoint_dir,
        dataset_path=args.dataset,
        opening_suite=args.opening_suite,
        opening_limit=args.opening_limit,
        profile=args.profile,
        games_per_pair=args.games_per_pair,
        seed=args.seed,
        output_json=args.output_json,
    )

    print(f"\nRL Checkpoint Score: {get_game_spec(args.game).display_name}")
    print(f"Checkpoint: {args.checkpoint_dir}")
    print(f"Promotion passed: {result['promotion_passed']}")
    print(f"Play score: {result['score']:.3f}")
    print(f"Hard-gate score: {result['hard_gate_score']:.3f}")
    components = result["components"]
    print(f"Tactical: {components['tactical_accuracy']:.1%}")
    if components["tactical_holdout_accuracy"] is not None:
        print(f"Tactical holdout: {components['tactical_holdout_accuracy']:.1%}")
    if components["policy_top1"] is not None:
        print(f"Policy top-1: {components['policy_top1']:.1%}")
    if components["policy_top3"] is not None:
        print(f"Policy top-3: {components['policy_top3']:.1%}")
    if components["value_mae"] is not None:
        print(f"Value MAE: {components['value_mae']:.3f}")
    print(f"Avg play reward: {components['avg_play_reward']:.3f}")
    print(
        "Latency: "
        f"avg={components['avg_decision_ms']:.1f}ms "
        f"p95={components['p95_decision_ms']:.1f}ms"
    )
    print("Gates:")
    for gate in result["gates"]:
        value = gate.get("value")
        threshold = gate.get("threshold")
        value_s = "n/a" if value is None else f"{value:.3f}"
        threshold_s = "n/a" if threshold is None else f"{threshold:.3f}"
        status = "PASS" if gate["passed"] else "FAIL"
        print(f"  {status} {gate['name']}: {value_s} >= {threshold_s}")
    if args.output_json:
        print(f"Output: {args.output_json}")


if __name__ == "__main__":
    main()
