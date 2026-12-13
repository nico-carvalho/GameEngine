"""
Match viewer: display match results and statistics.
"""

from __future__ import annotations

from engine.environment import MatchResult


def print_match_summary(results: list[MatchResult]) -> None:
    """Print a summary table of multiple match results."""
    if not results:
        print("No matches to display.")
        return

    print(f"\n{'=' * 70}")
    print(f"  Match Summary: {results[0].game_name}")
    print(f"  Total games: {len(results)}")
    print(f"{'=' * 70}")

    labels = results[0].agent_labels
    players = sorted(labels.keys() | {pid for result in results for pid in result.rewards})

    # Win counts
    wins: dict[int, int] = {p: 0 for p in players}
    draws = 0
    losses = 0
    aborted = 0
    total_turns = 0
    total_time = 0.0

    for r in results:
        total_turns += r.num_turns
        total_time += r.total_time_sec
        if not r.terminated_cleanly:
            aborted += 1
            continue
        w = r.winner
        if w is not None:
            wins[w] = wins.get(w, 0) + 1
        elif len(r.rewards) == 1:
            losses += 1
        else:
            draws += 1

    print()
    played = len(results) - aborted
    if aborted:
        print(f"  Aborted: {aborted}")
    for p in players:
        label = labels.get(p, f"P{p}")
        rate = f"{wins[p] / played:.1%}" if played else "n/a"
        print(f"  P{p} ({label:>15s}): {wins[p]:>4d} wins ({rate})")
    if draws:
        print(f"  {'Draws':>22s}: {draws:>4d}")
    if losses:
        print(f"  {'Losses':>22s}: {losses:>4d}")

    print()
    print(f"  Avg turns: {total_turns / len(results):.1f}")
    print(f"  Avg time:  {total_time / len(results):.3f}s")
    print(f"  Total time: {total_time:.1f}s")
    print(f"{'=' * 70}\n")
