"""
Match viewer: display match results and statistics.
"""

from __future__ import annotations

from typing import Dict, List

from engine.environment import MatchResult


def print_match_summary(results: List[MatchResult]) -> None:
    """Print a summary table of multiple match results."""
    if not results:
        print("No matches to display.")
        return

    print(f"\n{'='*70}")
    print(f"  Match Summary: {results[0].game_name}")
    print(f"  Total games: {len(results)}")
    print(f"{'='*70}")

    # Collect agent labels from first match
    labels = results[0].agent_labels
    players = sorted(labels.keys())

    # Win counts
    wins: Dict[int, int] = {p: 0 for p in players}
    draws = 0
    total_turns = 0
    total_time = 0.0

    for r in results:
        w = r.winner
        if w is not None:
            wins[w] = wins.get(w, 0) + 1
        else:
            draws += 1
        total_turns += r.num_turns
        total_time += r.total_time_sec

    print()
    for p in players:
        label = labels.get(p, f"P{p}")
        wr = wins[p] / len(results) * 100 if results else 0
        print(f"  P{p} ({label:>15s}): {wins[p]:>4d} wins ({wr:5.1f}%)")
    if draws:
        print(f"  {'Draws':>22s}: {draws:>4d}")

    print()
    print(f"  Avg turns: {total_turns / len(results):.1f}")
    print(f"  Avg time:  {total_time / len(results):.3f}s")
    print(f"  Total time: {total_time:.1f}s")
    print(f"{'='*70}\n")
