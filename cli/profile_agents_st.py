"""Agent-focused profiler for Schotten Totten.

Measures decision time + top hotspots for AlphaBeta and MCTS on a
realistic mid-game state. Designed to diagnose regressions introduced
by heuristic / rollout / determinization changes.

Baselines (see PROFILER.md, session 2, April 2026):
    AlphaBeta depth=3 : ~5-10 s per game (with heuristic_fast skipping
                        _virtual_claimables + move ordering + Star1).
    MCTS 300 iter     : ~13-15 s per game.

Usage::

    python -m cli.profile_agents_st                 # baseline summary
    python -m cli.profile_agents_st --cprofile       # + top-30 hotspots
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import random
import time
from io import StringIO
from typing import Any, Callable

from agents.determinization import wrap_if_imperfect
from agents.heuristic_agent import HeuristicAgent
from agents.mcts_agent import MCTSAgent
from agents.tree_search_agent import AlphaBetaAgent
from engine.environment import Environment
from engine.game import Game
from games.schotten_totten.game import SchottenTottenGame


def _advance_to_midgame(game: Game, state: Any, rng: random.Random, plies: int) -> Any:
    for _ in range(plies):
        if game.is_terminal(state):
            break
        if game.is_chance_node(state):
            game.apply_action(state, game.sample_chance_action(state, rng))
            continue
        actions = game.legal_actions(state)
        if not actions:
            break
        game.apply_action(state, rng.choice(actions))
    return state


def _build_game_and_state(seed: int, plies: int):
    game = SchottenTottenGame(seed=seed)
    state = game.initial_state()
    rng = random.Random(seed + 1)
    state = _advance_to_midgame(game, state, rng, plies)
    return game, state


def _time_n_decisions(
    make_agent: Callable[[Game], Any],
    n: int,
    seed: int,
    plies: int,
    pimc: bool,
) -> float:
    """Run ``n`` back-to-back agent decisions from a mid-game state."""
    total = 0.0
    for i in range(n):
        game, state = _build_game_and_state(seed + i, plies)
        agent = make_agent(game)
        if pimc:
            agent = wrap_if_imperfect(agent, game, num_worlds=1, seed=seed + i)
        t0 = time.perf_counter()
        agent.select_action(game, state)
        total += time.perf_counter() - t0
    return total


def _run_cprofile_decisions(
    make_agent: Callable[[Game], Any],
    n: int,
    seed: int,
    plies: int,
    pimc: bool,
    sort_key: str,
    top: int,
) -> None:
    pr = cProfile.Profile()

    def _play():
        for i in range(n):
            game, state = _build_game_and_state(seed + i, plies)
            agent = make_agent(game)
            if pimc:
                agent = wrap_if_imperfect(agent, game, num_worlds=1, seed=seed + i)
            agent.select_action(game, state)

    pr.enable()
    _play()
    pr.disable()

    stream = StringIO()
    stats = pstats.Stats(pr, stream=stream)
    stats.sort_stats(sort_key)
    stats.print_stats(top)
    print(stream.getvalue())


def _run_full_game_cprofile(
    sort_key: str,
    top: int,
    seed: int,
    pimc: bool,
) -> None:
    """cProfile a full Heuristic vs AlphaBeta Schotten Totten game."""
    pr = cProfile.Profile()

    def _play():
        game = SchottenTottenGame(seed=seed)
        h = HeuristicAgent(label="H")
        ab = AlphaBetaAgent(depth=3, label="AB")
        if pimc:
            h = wrap_if_imperfect(h, game, num_worlds=1, seed=seed)
            ab = wrap_if_imperfect(ab, game, num_worlds=1, seed=seed + 1)
        env = Environment(game, [h, ab], verbose=False, max_turns=10_000)
        env.run()

    pr.enable()
    _play()
    pr.disable()

    stream = StringIO()
    stats = pstats.Stats(pr, stream=stream)
    stats.sort_stats(sort_key)
    stats.print_stats(top)
    print(stream.getvalue())


def _heading(text: str) -> None:
    print()
    print("=" * 72)
    print(text)
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plies", type=int, default=20,
                        help="Random plies to advance before profiling.")
    parser.add_argument("--decisions", type=int, default=5,
                        help="Number of agent decisions to time.")
    parser.add_argument("--mcts-iterations", type=int, default=300)
    parser.add_argument("--ab-depth", type=int, default=3)
    parser.add_argument("--pimc", action="store_true",
                        help="Wrap agents in DeterminizationWrapper(K=1).")
    parser.add_argument("--cprofile", action="store_true")
    parser.add_argument("--full-game", action="store_true",
                        help="cProfile a full Heuristic vs AlphaBeta game instead.")
    parser.add_argument("--sort", default="cumulative",
                        help="cProfile sort key (cumulative, tottime, ncalls).")
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()

    if args.full_game:
        _heading(
            "cProfile: full ST game Heuristic vs AlphaBeta "
            f"(depth={args.ab_depth}, pimc={args.pimc})"
        )
        _run_full_game_cprofile(args.sort, args.top, args.seed, args.pimc)
        return

    def make_ab(game: Game):
        return AlphaBetaAgent(depth=args.ab_depth, label=f"AB-d{args.ab_depth}")

    def make_mcts(game: Game):
        return MCTSAgent(iterations=args.mcts_iterations, label="MCTS")

    def make_heur(game: Game):
        return HeuristicAgent(label="H")

    _heading("Decision timings (Schotten Totten mid-game)")
    configs = [
        ("HeuristicAgent", make_heur),
        (f"AlphaBeta(depth={args.ab_depth})", make_ab),
        (f"MCTS({args.mcts_iterations} iter)", make_mcts),
    ]
    for label, factory in configs:
        elapsed = _time_n_decisions(
            factory, args.decisions, args.seed, args.plies, args.pimc
        )
        per = elapsed / args.decisions
        print(
            f"  {label:<30s}  {args.decisions:>3d} decisions  "
            f"total {elapsed:>7.2f}s   per-move {per*1000:>7.1f} ms"
        )

    if args.cprofile:
        for label, factory in configs:
            _heading(
                f"cProfile top-{args.top} ({label}, pimc={args.pimc})"
            )
            _run_cprofile_decisions(
                factory,
                args.decisions,
                args.seed,
                args.plies,
                args.pimc,
                args.sort,
                args.top,
            )


if __name__ == "__main__":
    main()
