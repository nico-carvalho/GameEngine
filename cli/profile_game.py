"""
CLI tool: Profile game performance.

Measures the speed of core operations (legal_actions, apply_action,
heuristic, clone_state) and full-game throughput. Also supports
Python cProfile output for deeper analysis.

Usage:
    python -m cli.profile_game --game odin
    python -m cli.profile_game --game schotten_totten --num-games 200 --turns 500
    python -m cli.profile_game --game schotten_totten --turns 500 --cprofile
    python -m cli.profile_game --game kingdomino --num-players 4 --cprofile --sort cumtime
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import random
import time
from io import StringIO
from typing import Any, Dict

from cli.argparse_common import add_game_arg, add_seed_arg
from engine.game import Game
from games.registry import make_game


def _step_game_once(game: Game, state: Any, rng_obj: random.Random) -> bool:
    """Apply one transition: resolve chance nodes or one player action.

    Returns True if an action was applied, False if terminal or stuck.
    Matches Environment / self-play behavior so benchmarks are not stuck at
    chance nodes (e.g. Schotten Totten after PLAY).
    """
    if game.is_terminal(state):
        return False
    if game.is_chance_node(state):
        outcomes = game.chance_outcomes(state)
        if not outcomes:
            return False
        action = outcomes[rng_obj.randrange(len(outcomes))][0]
        game.apply_action(state, action)
        return True
    actions = game.legal_actions(state)
    if not actions:
        return False
    game.apply_action(state, rng_obj.choice(actions))
    return True


def _time_op(fn, n: int = 100) -> Dict[str, float]:
    """Time a function n times and return stats in microseconds."""
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e6)
    times.sort()
    return {
        "mean_us": sum(times) / len(times),
        "median_us": times[len(times) // 2],
        "min_us": times[0],
        "max_us": times[-1],
        "p95_us": times[int(len(times) * 0.95)],
        "calls": n,
    }


def _benchmark_operations(game: Game, seed: int, turns: int) -> Dict[str, Any]:
    """Benchmark individual operations on a game mid-play."""
    rng = random.Random(seed)
    state = game.initial_state()

    # Advance to mid-game
    mid = min(turns // 4, 20)
    for _ in range(mid):
        if game.is_terminal(state):
            break
        if not _step_game_once(game, state, rng):
            break

    if game.is_terminal(state):
        state = game.initial_state()

    results = {}

    # legal_actions
    results["legal_actions"] = _time_op(lambda: game.legal_actions(state), n=500)

    # apply_action + undo_action
    def apply_undo():
        actions = game.legal_actions(state)
        if actions:
            undo = game.apply_action(state, actions[0])
            game.undo_action(state, undo)

    results["apply_undo"] = _time_op(apply_undo, n=500)

    # heuristic
    pid = game.current_player(state)
    results["heuristic"] = _time_op(lambda: game.heuristic(state, pid), n=500)

    # clone_state
    results["clone_state"] = _time_op(lambda: game.clone_state(state), n=200)

    return results


def _benchmark_throughput(game: Game, seed: int, num_games: int) -> Dict[str, float]:
    """Measure full random-game throughput."""
    rng_obj = random.Random(seed)
    total_turns = 0
    t0 = time.perf_counter()

    for _g in range(num_games):
        state = game.initial_state()
        for _ in range(100_000):
            if game.is_terminal(state):
                break
            if not _step_game_once(game, state, rng_obj):
                break
            total_turns += 1

    elapsed = time.perf_counter() - t0
    return {
        "games": num_games,
        "total_turns": total_turns,
        "elapsed_sec": elapsed,
        "turns_per_sec": total_turns / elapsed if elapsed > 0 else 0,
        "games_per_sec": num_games / elapsed if elapsed > 0 else 0,
        "avg_turns_per_game": total_turns / num_games if num_games > 0 else 0,
    }


def _run_cprofile(game: Game, seed: int, turns: int, sort_key: str) -> None:
    """Run cProfile on a random game and print stats."""
    rng_obj = random.Random(seed)

    def play():
        state = game.initial_state()
        for _ in range(turns):
            if game.is_terminal(state):
                break
            if not _step_game_once(game, state, rng_obj):
                break

    profiler = cProfile.Profile()
    profiler.enable()
    play()
    profiler.disable()

    stream = StringIO()
    stats = pstats.Stats(profiler, stream=stream)
    stats.sort_stats(sort_key)
    stats.print_stats(40)
    print(stream.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile game performance")
    add_game_arg(parser)
    parser.add_argument("--num-players", type=int, default=2)
    parser.add_argument("--turns", type=int, default=500,
                        help="Max turns per game for profiling")
    parser.add_argument("--num-games", type=int, default=50,
                        help="Number of full games for throughput benchmark")
    add_seed_arg(parser, default=42)
    parser.add_argument("--cprofile", action="store_true",
                        help="Run cProfile for hotspot analysis")
    parser.add_argument("--sort", default="cumtime",
                        help="cProfile sort key (cumtime, tottime, calls)")
    args = parser.parse_args()

    game = make_game(args.game, num_players=args.num_players, seed=args.seed)

    print(f"Profiling: {game.name} ({args.num_players} players)")
    print("=" * 60)

    # Operation benchmarks
    print("\n1. Operation Benchmarks (microseconds)")
    print("-" * 60)
    ops = _benchmark_operations(game, args.seed, args.turns)
    for op_name, stats in ops.items():
        print(
            f"  {op_name:<20s}: "
            f"mean={stats['mean_us']:>8.1f}  "
            f"median={stats['median_us']:>8.1f}  "
            f"p95={stats['p95_us']:>8.1f}  "
            f"min={stats['min_us']:>6.1f}  "
            f"max={stats['max_us']:>8.1f}"
        )

    # Throughput benchmark
    print(f"\n2. Throughput ({args.num_games} random games)")
    print("-" * 60)
    tp = _benchmark_throughput(game, args.seed, args.num_games)
    print(f"  Total turns:        {tp['total_turns']:>10,d}")
    print(f"  Elapsed:            {tp['elapsed_sec']:>10.2f}s")
    print(f"  Turns/sec:          {tp['turns_per_sec']:>10,.0f}")
    print(f"  Games/sec:          {tp['games_per_sec']:>10,.1f}")
    print(f"  Avg turns/game:     {tp['avg_turns_per_game']:>10,.1f}")

    # cProfile
    if args.cprofile:
        print(f"\n3. cProfile Hotspots (sorted by {args.sort}, top 40)")
        print("-" * 60)
        _run_cprofile(game, args.seed, args.turns, args.sort)

    print("\nDone.")


if __name__ == "__main__":
    main()
