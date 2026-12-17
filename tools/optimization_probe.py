"""Reproducible game/profile inventory and optional low-budget timing probe.

Run as python -m tools.optimization_probe. Output goes to stdout only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import time
from typing import Any

from agents.defaults import (
    ALL_PROFILES,
    VALID_AGENT_KEYS,
    _code_default_heuristic_weights,
    create_agent,
)
from agents.determinization import wrap_if_imperfect
from agents.profiles import play_worlds
from engine.game import Game
from experiments.search_benchmarking import (
    MATRIX_PROFILES,
    build_search_benchmark_agent,
    resolved_agent_settings,
)
from games.registry import get_game_keys, make_game
from interface.game_session import build_session

SEED = 19


def digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


def settings(agent: Any, game: Game, worlds: int = 1) -> dict[str, Any]:
    return resolved_agent_settings(agent, game, pimc_worlds=worlds)


def profiles(key: str, game: Game) -> dict[str, Any]:
    """Capture production defaults separately from the reduced benchmark."""
    result = {}
    for model in VALID_AGENT_KEYS:
        session = build_session(key, [model] + ["human"] * (game.num_players - 1), seed=SEED)
        result[model] = {
            "web": settings(session.agents[0], session.game),
            **{
                name: settings(
                    create_agent(model, game=game, seed=SEED, profile=profile),
                    game,
                    play_worlds(game)
                    if profile.name in {"interactive", "tournament"}
                    else profile.pimc_worlds,
                )
                for name, profile in ALL_PROFILES.items()
            },
            **{
                name: settings(
                    build_search_benchmark_agent(model, game=game, profile=profile, seed=SEED), game
                )
                for name, profile in MATRIX_PROFILES.items()
            },
        }
    return result


def observation(game: Game, state: Any) -> dict[str, Any]:
    chance = game.is_chance_node(state)
    actions = game.legal_actions(state)
    return {
        "player": game.current_player(state),
        "chance": chance,
        "moves": [game.action_to_int(state, action) for action in actions],
        "views": [digest(game.observation_tensor(state, p)) for p in range(game.num_players)],
        "terminal": game.is_terminal(state),
    }


def walk(game: Game) -> list[dict[str, Any]]:
    """Compare cold and populated positions, including a sibling branch after undo."""
    state = game.initial_state()
    rng = random.Random(SEED)
    trace = []
    for _ in range(24):
        before = observation(game, state)
        trace.append(before)
        if before["terminal"]:
            break
        exact = game.state_key(state)
        before_action: str | int
        if before["chance"]:
            action = game.sample_chance_action(state, rng)
            before_action = game.render_action(action)
        else:
            actions = game.legal_actions(state)
            action = rng.choice(actions)
            before_action = game.action_to_int(state, action)
            sibling = actions[-1] if actions[0] == action else actions[0]
            token = game.apply_action(state, sibling)
            game.legal_actions(state)
            game.undo_action(state, token)
            if observation(game, state) != before or game.state_key(state) != exact:
                raise AssertionError(f"{game.name} sibling undo at step {len(trace)}")
        token = game.apply_action(state, action)
        game.undo_action(state, token)
        if observation(game, state) != before or game.state_key(state) != exact:
            raise AssertionError(f"{game.name} undo at step {len(trace)}")
        before["choice"] = before_action
        game.apply_action(state, action)
    return trace


def snapshot(key: str) -> dict[str, Any]:
    game = make_game(key, seed=SEED)
    return {
        "default_weights": digest(
            _code_default_heuristic_weights("solitaire" if key == "solitaire_legacy" else key)
        ),
        "recommendations": [
            game.recommended_alphabeta_depth(),
            game.recommended_mcts_truncation(),
            game.recommended_progressive_widening(),
            game.recommended_maxn_beam_width(),
        ],
        "trace": digest(walk(game)),
        "profiles": {name: digest(values) for name, values in profiles(key, game).items()},
    }


def measure(key: str, model: str, seed: int) -> dict[str, Any]:
    game = make_game(key, seed=seed)
    state = game.initial_state()
    agent = build_search_benchmark_agent(
        model, game=game, profile=MATRIX_PROFILES["tiny"], depth=1, seed=seed
    )
    wrapped = wrap_if_imperfect(agent, game, num_worlds=1, seed=seed)
    legal = game.legal_actions(state)
    samples = []
    for phase in ("first", "repeat"):
        start = time.perf_counter_ns()
        action = wrapped.select_action(game, state)
        ms = (time.perf_counter_ns() - start) / 1e6
        if action not in legal:
            raise AssertionError((key, model, phase))
        stats = agent.last_search_stats()
        samples.append(
            {
                "phase": phase,
                "elapsed_ms": round(ms, 4),
                "move": game.action_to_int(state, action),
                "iterations": stats.iterations if stats else None,
                "nodes": stats.extra.get("node_count") if stats else None,
                "reuse": stats.extra.get("tree_reuse") if stats else None,
                "timeout": stats.extra.get("timed_out") if stats else None,
            }
        )
    return {
        "game": key,
        "seed": seed,
        "actor": game.current_player(state),
        "model": model,
        "settings": settings(wrapped, game),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--timings", type=int, default=0, metavar="SEEDS")
    mode.add_argument("--profiles", action="store_true")
    parser.add_argument("--games", nargs="+", choices=get_game_keys(), default=get_game_keys())
    args = parser.parse_args()
    if args.timings < 0:
        parser.error("--timings must be non-negative")
    report: dict[str, Any]
    if args.timings:
        report = {
            "python": platform.python_version(),
            "system": platform.platform(),
            "rows": [
                measure(key, model, seed)
                for key in args.games
                for model in VALID_AGENT_KEYS
                for seed in range(SEED, SEED + args.timings)
            ],
        }
    elif args.profiles:
        report = {key: profiles(key, make_game(key, seed=SEED)) for key in args.games}
    else:
        report = {key: snapshot(key) for key in args.games}
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
