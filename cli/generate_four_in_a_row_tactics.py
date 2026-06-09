"""Generate synthetic 4 in a Row tactical RL examples."""

from __future__ import annotations

import argparse

from rl.four_in_a_row_data import (
    generate_tactical_search_examples,
    write_search_examples,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 4IR tactical search-data JSONL")
    parser.add_argument("--count", type=int, default=1_000)
    parser.add_argument("--max-random-plies", type=int, default=18)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--out",
        default="artifacts/search_data/4ir_tactics.jsonl",
        help="Output JSONL path.",
    )
    args = parser.parse_args()

    examples = generate_tactical_search_examples(
        count=args.count,
        seed=args.seed,
        max_random_plies=args.max_random_plies,
    )
    write_search_examples(args.out, examples)

    print("\n4IR tactical data")
    print(f"Examples: {len(examples)}")
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
