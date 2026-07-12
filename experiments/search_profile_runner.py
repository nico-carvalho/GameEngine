"""Reusable full-game search-agent profiling helpers."""

from __future__ import annotations

import cProfile
import pstats
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agents.defaults import TOURNAMENT, make_random
from agents.determinization import wrap_if_imperfect
from engine.environment import MatchResult, MoveRecord
from engine.errors import MaxTurnsExceeded
from experiments.match_runner import run_match
from experiments.search_benchmarking import (
    TOURNAMENT_SEARCH_PROFILE,
    SearchBenchmarkProfile,
    build_search_benchmark_agent,
    serializable_search_stats,
)
from games.registry import get_game_spec, make_game


def _make_default_game(game_key: str, seed: int | None) -> Any:
    spec = get_game_spec(game_key)
    return make_game(game_key, num_players=spec.default_players, seed=seed)


@dataclass
class ProfileEntry:
    """One pstats function row."""

    function: str
    file: str
    line: int
    primitive_calls: int
    total_calls: int
    self_time_sec: float
    cumulative_time_sec: float
    self_pct: float
    cumulative_pct: float


@dataclass
class ProfileRun:
    """Structured result for one game/model profile."""

    game: str
    model: str
    model_label: str
    seed: int
    status: str
    profile_time_sec: float
    wall_time_sec: float
    primitive_calls: int = 0
    total_calls: int = 0
    winner: int | None = None
    reward_random: float | None = None
    reward_model: float | None = None
    turns: int | None = None
    model_moves: int = 0
    model_avg_ms: float = 0.0
    model_p50_ms: float = 0.0
    model_p95_ms: float = 0.0
    model_max_ms: float = 0.0
    search_stats: dict[str, Any] = field(default_factory=dict)
    top_cumulative: list[ProfileEntry] = field(default_factory=list)
    top_self: list[ProfileEntry] = field(default_factory=list)
    error: str | None = None


def percentile(values: list[float], q: float) -> float:
    """Return a simple nearest-rank percentile for profile timings."""

    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(int(len(ordered) * q), len(ordered) - 1)
    return ordered[idx]


def _relpath(path: str, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(root))
    except (OSError, ValueError):
        return path


def _top_entries(
    stats: pstats.Stats,
    *,
    root: Path,
    sort_by: str,
    total_time: float,
    top: int,
) -> list[ProfileEntry]:
    key_index = 3 if sort_by == "cumulative" else 2
    rows = sorted(
        stats.stats.items(),
        key=lambda item: item[1][key_index],
        reverse=True,
    )[:top]
    entries: list[ProfileEntry] = []
    for (filename, line, func_name), (
        primitive,
        total,
        self_time,
        cum_time,
        _callers,
    ) in rows:
        entries.append(
            ProfileEntry(
                function=func_name,
                file=_relpath(filename, root),
                line=line,
                primitive_calls=primitive,
                total_calls=total,
                self_time_sec=self_time,
                cumulative_time_sec=cum_time,
                self_pct=(self_time / total_time * 100.0 if total_time else 0.0),
                cumulative_pct=(cum_time / total_time * 100.0 if total_time else 0.0),
            )
        )
    return entries


def make_profile_model(
    model_key: str,
    game: Any,
    seed: int,
    profile: SearchBenchmarkProfile,
) -> Any:
    """Construct one profiled search/model agent."""

    return build_search_benchmark_agent(
        model_key,
        game=game,
        profile=profile,
        seed=seed,
        reuse_tree=True,
    )


def profile_random_vs_model(
    *,
    game_key: str,
    model_key: str,
    seed: int,
    top: int,
    profile: SearchBenchmarkProfile = TOURNAMENT_SEARCH_PROFILE,
    max_model_moves: int | None = None,
) -> ProfileRun:
    """Profile a match, optionally stopping after a bounded number of model moves."""

    root = Path.cwd().resolve()
    game = _make_default_game(game_key, seed)
    random_agent = make_random(label="Random") if game.num_players > 1 else None
    model_agent = make_profile_model(model_key, game, seed, profile)

    profiler = cProfile.Profile()
    result_holder: dict[str, Any] = {}
    wall_start = time.perf_counter()
    try:
        profiler.enable()
        agents = [model_agent] if game.num_players == 1 else [random_agent, model_agent]
        if max_model_moves is None:
            result_holder["match"] = run_match(
                game,
                agents,
                chance_seed=seed,
                strict=True,
                strict_reproducible=True,
                pimc_worlds=TOURNAMENT.pimc_worlds,
                max_turns=game.max_game_length,
            )
        else:
            result_holder["match"] = _run_bounded_profile_match(
                game,
                agents,
                seed=seed,
                max_model_moves=max_model_moves,
            )
        profiler.disable()
        match = result_holder["match"]
        status = "ok" if match.terminated_cleanly else "step_limit"
        error = None
    except MaxTurnsExceeded as exc:
        profiler.disable()
        if game.num_players == 1:
            result_holder["match"] = MatchResult(
                game_name=game.name,
                rewards={0: 0.0},
                num_turns=exc.max_turns,
                terminated_cleanly=False,
                abort_reason=type(exc).__name__,
            )
            status = "max_turns_loss"
            error = None
        else:
            status = "error"
            error = repr(exc)
    except Exception as exc:
        profiler.disable()
        status = "error"
        error = repr(exc)

    wall_time = time.perf_counter() - wall_start
    stats = pstats.Stats(profiler)
    total_time = max(
        stats.total_tt,
        *(row[3] for row in stats.stats.values()),
        0.0,
    )
    run = ProfileRun(
        game=game_key,
        model=model_key,
        model_label=getattr(model_agent, "label", type(model_agent).__name__),
        seed=seed,
        status=status,
        profile_time_sec=total_time,
        wall_time_sec=wall_time,
        primitive_calls=stats.prim_calls,
        total_calls=stats.total_calls,
        top_cumulative=_top_entries(
            stats,
            root=root,
            sort_by="cumulative",
            total_time=total_time,
            top=top,
        ),
        top_self=_top_entries(
            stats,
            root=root,
            sort_by="self",
            total_time=total_time,
            top=top,
        ),
        error=error,
    )

    match = result_holder.get("match")
    if match is not None:
        model_pid = 0 if game.num_players == 1 else 1
        model_times = [move.elapsed_sec for move in match.moves if move.player_id == model_pid]
        run.winner = match.winner
        run.reward_random = None if game.num_players == 1 else match.rewards.get(0)
        run.reward_model = match.rewards.get(model_pid)
        run.turns = match.num_turns
        run.model_moves = len(model_times)
        run.model_avg_ms = statistics.mean(model_times) * 1000.0 if model_times else 0.0
        run.model_p50_ms = percentile(model_times, 0.50) * 1000.0
        run.model_p95_ms = percentile(model_times, 0.95) * 1000.0
        run.model_max_ms = max(model_times) * 1000.0 if model_times else 0.0

    run.search_stats = serializable_search_stats(model_agent)

    return run


def _run_bounded_profile_match(
    game: Any,
    agents: list[Any],
    *,
    seed: int,
    max_model_moves: int,
) -> MatchResult:
    """Run enough real game flow to time a fixed number of model decisions."""
    if max_model_moves < 1:
        raise ValueError("max_model_moves must be >= 1")
    model_pid = 0 if game.num_players == 1 else 1
    safe_agents = [
        wrap_if_imperfect(
            agent,
            game,
            num_worlds=TOURNAMENT.pimc_worlds,
            seed=seed + player_id,
        )
        for player_id, agent in enumerate(agents)
    ]
    for agent in safe_agents:
        agent.reset()
    state = game.initial_state()
    chance_rng = random.Random(seed)
    moves: list[MoveRecord] = []
    turn = 0
    model_moves = 0
    started = time.perf_counter()

    while not game.is_terminal(state) and turn < game.max_game_length:
        if game.is_chance_node(state):
            game.apply_action(state, game.sample_chance_action(state, chance_rng))
            turn += 1
            continue
        player_id = game.current_player(state)
        before = time.perf_counter()
        action = safe_agents[player_id].select_action(game, state)
        elapsed = time.perf_counter() - before
        legal = game.legal_actions(state)
        if action not in legal:
            raise ValueError(f"profiled agent returned illegal action {action!r}")
        game.apply_action(state, action)
        moves.append(MoveRecord(turn, player_id, action, elapsed))
        turn += 1
        if player_id == model_pid:
            model_moves += 1
            if model_moves >= max_model_moves:
                break

    terminal = game.is_terminal(state)
    rewards = (
        game.rewards(state)
        if terminal
        else {player_id: 0.0 for player_id in range(game.num_players)}
    )
    return MatchResult(
        game_name=game.name,
        rewards=rewards,
        num_turns=turn,
        moves=moves,
        total_time_sec=time.perf_counter() - started,
        agent_labels={
            player_id: getattr(agent, "label", type(agent).__name__)
            for player_id, agent in enumerate(safe_agents)
        },
        terminated_cleanly=terminal,
        abort_reason=None if terminal else "profile_model_move_limit",
        terminal_reason=game.terminal_reason(state) if terminal else None,
        state_metrics=game.state_metrics(state),
    )


def print_profile_run(run: ProfileRun, top_display: int) -> None:
    """Print one profile run in the CLI's human-readable format."""

    print()
    print("=" * 88)
    print(
        f"{run.game} | Random vs {run.model_label} | seed={run.seed} | "
        f"status={run.status} | profile={run.profile_time_sec:.3f}s"
    )
    print("=" * 88)
    if run.error:
        print(f"ERROR: {run.error}")
        return
    print(
        f"winner={run.winner} rewards=(random={run.reward_random}, "
        f"model={run.reward_model}) turns={run.turns} "
        f"model_moves={run.model_moves} avg={run.model_avg_ms:.1f}ms "
        f"p50={run.model_p50_ms:.1f}ms p95={run.model_p95_ms:.1f}ms "
        f"max={run.model_max_ms:.1f}ms"
    )
    print("\nTop cumulative:")
    for entry in run.top_cumulative[:top_display]:
        print(
            f"  {entry.cumulative_time_sec:8.3f}s {entry.cumulative_pct:5.1f}% "
            f"{entry.total_calls:>9} calls  "
            f"{entry.file}:{entry.line}::{entry.function}"
        )
    print("\nTop self:")
    for entry in run.top_self[:top_display]:
        print(
            f"  {entry.self_time_sec:8.3f}s {entry.self_pct:5.1f}% "
            f"{entry.total_calls:>9} calls  "
            f"{entry.file}:{entry.line}::{entry.function}"
        )


def profile_run_to_jsonable(run: ProfileRun) -> dict[str, Any]:
    """Convert a profile run to JSON-serializable primitives."""

    return asdict(run)
