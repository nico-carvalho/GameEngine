"""Reusable full-game search-agent profiling helpers."""

from __future__ import annotations

import cProfile
import pstats
import random
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

from agents.base import Agent
from agents.defaults import TOURNAMENT, make_random
from agents.determinization import wrap_if_imperfect
from agents.model_catalog import get_model_descriptor
from engine.environment import MatchObserver, MatchResult, MoveRecord
from engine.errors import MaxTurnsExceeded
from engine.game import Game
from experiments.match_runner import run_match
from experiments.search_benchmarking import (
    TOURNAMENT_SEARCH_PROFILE,
    SearchBenchmarkProfile,
    StatsPayload,
    build_search_benchmark_agent,
    collect_benchmark_provenance,
    json_safe,
    resolved_agent_settings,
    search_model_keys,
    serializable_search_stats,
    stable_case_seeds,
)
from games.registry import get_game_spec, make_game


class _ProfileStats(Protocol):
    """Dynamic CPython pstats fields not declared in the library stub."""

    stats: dict[tuple[str, int, str], tuple[int, int, float, float, Any]]
    total_tt: float
    prim_calls: int
    total_calls: int


def validate_profile_settings(game_key: str, num_players: int | None, pimc_worlds: int) -> int:
    spec = get_game_spec(game_key)
    players = spec.default_players if num_players is None else num_players
    if type(pimc_worlds) is not int or pimc_worlds < 1:
        raise ValueError("pimc_worlds must be >= 1")
    if type(players) is not int or not spec.min_players <= players <= spec.max_players:
        raise ValueError(f"{game_key} supports {spec.min_players}-{spec.max_players} players")
    return players


@dataclass(frozen=True)
class ProfileRequest:
    """JSON-safe inputs for one benchmark profile, independent of worker state."""

    game_key: str
    model_key: str
    seed: int
    profile: SearchBenchmarkProfile
    pimc_worlds: int
    num_players: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProfileRequest:
        # Older profiler requests always enabled reuse, even for matrix budgets.
        profile = SearchBenchmarkProfile(**{"reuse_tree": True, **data["profile"]})
        return cls(**{**data, "profile": profile})

    def resolve(self) -> ResolvedProfile:
        count = validate_profile_settings(self.game_key, self.num_players, self.pimc_worlds)
        if type(self.seed) is not int:
            raise ValueError("A profile requires an integer seed")
        if self.model_key not in search_model_keys():
            raise ValueError(f"unknown search model key: {self.model_key}")
        descriptor = get_model_descriptor(self.model_key)
        if (
            descriptor.supported_games is not None
            and self.game_key not in descriptor.supported_games
        ):
            raise ValueError(f"{self.model_key} does not support {self.game_key}")
        seeds = stable_case_seeds(self.seed, self.game_key, count)
        return ResolvedProfile(
            self,
            count,
            0 if count == 1 else 1,
            seeds["case_id"],
            seeds["deal_seed"],
            seeds["chance_seed"],
            tuple(seeds["agent_seeds"][i] for i in range(count)),
            tuple(seeds["determinization_seeds"][i] for i in range(count)),
        )


@dataclass(frozen=True)
class ResolvedProfile:
    """Seat assignments and independent streams. Live agents and caches stay local."""

    request: ProfileRequest
    players: int
    model_pid: int
    case_id: str
    deal_seed: int
    chance_seed: int
    agent_seeds: tuple[int, ...]
    determinization_seeds: tuple[int, ...]

    def seed_metadata(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "base_seed": self.request.seed,
            "deal_seed": self.deal_seed,
            "chance_seed": self.chance_seed,
            "agent_seeds": dict(enumerate(self.agent_seeds)),
            "determinization_seeds": dict(enumerate(self.determinization_seeds)),
        }

    def build(self) -> tuple[Game, list[Agent]]:
        """Build raw agents. The runner records their settings before sampling."""
        game = make_game(self.request.game_key, num_players=self.players, seed=self.deal_seed)
        model = make_profile_model(
            self.request.model_key, game, self.agent_seeds[self.model_pid], self.request.profile
        )
        return game, [
            model if seat == self.model_pid else make_random(label="Random", seed=seed)
            for seat, seed in enumerate(self.agent_seeds)
        ]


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
    search_stats: StatsPayload = field(default_factory=StatsPayload)
    top_cumulative: list[ProfileEntry] = field(default_factory=list)
    top_self: list[ProfileEntry] = field(default_factory=list)
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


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
        cast(_ProfileStats, stats).stats.items(),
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
    game: Game,
    seed: int,
    profile: SearchBenchmarkProfile,
) -> Agent:
    """Construct one profiled search/model agent."""

    return build_search_benchmark_agent(
        model_key,
        game=game,
        profile=profile,
        seed=seed,
    )


def profile_random_vs_model(
    *,
    game_key: str,
    model_key: str,
    seed: int,
    top: int,
    profile: SearchBenchmarkProfile = TOURNAMENT_SEARCH_PROFILE,
    max_model_moves: int | None = None,
    pimc_worlds: int | None = None,
    num_players: int | None = None,
    provenance: dict[str, Any] | None = None,
    observer: MatchObserver | None = None,
) -> ProfileRun:
    """Profile a match, optionally stopping after a bounded number of model moves."""

    pimc_worlds = profile.worlds(game_key, pimc_worlds)
    plan = ProfileRequest(game_key, model_key, seed, profile, pimc_worlds, num_players).resolve()
    if max_model_moves is not None and max_model_moves < 1:
        raise ValueError("max_model_moves must be >= 1")
    players, model_pid = plan.players, plan.model_pid
    root = Path.cwd().resolve()
    provenance = provenance if provenance is not None else collect_benchmark_provenance()
    game, agents = plan.build()
    model_agent = agents[model_pid]
    effective = [resolved_agent_settings(agent, game, pimc_worlds=pimc_worlds) for agent in agents]
    agents = [
        wrap_if_imperfect(
            agent, game, num_worlds=pimc_worlds, seed=plan.determinization_seeds[seat]
        )
        for seat, agent in enumerate(agents)
    ]
    profiler = cProfile.Profile()
    result_holder: dict[str, Any] = {}
    wall_start = time.perf_counter()
    try:
        profiler.enable()
        if max_model_moves is None:
            result_holder["match"] = run_match(
                game,
                agents,
                chance_seed=plan.chance_seed,
                strict=True,
                strict_reproducible=True,
                pimc_worlds=pimc_worlds,
                max_turns=game.max_game_length,
                observer=observer,
            )
        else:
            result_holder["match"] = _run_bounded_profile_match(
                game,
                agents,
                seed=plan.chance_seed,
                max_model_moves=max_model_moves,
                pimc_worlds=pimc_worlds,
                observer=observer,
            )
        profiler.disable()
        match = result_holder["match"]
        if match.capped:
            status = "capped"
        elif match.terminated_cleanly:
            status = "ok"
        elif match.abort_reason == "profile_model_move_limit":
            status = "step_limit"
        else:
            status = "error"
        error = match.abort_reason if status == "error" else None
    except MaxTurnsExceeded as exc:
        profiler.disable()
        result_holder["match"] = getattr(exc, "partial_result", None) or MatchResult(
            game_name=game.name,
            rewards={},
            num_turns=exc.max_turns,
            terminated_cleanly=False,
            abort_reason=type(exc).__name__,
        )
        status = "capped"
        error = None
    except Exception as exc:
        profiler.disable()
        status = "error"
        error = repr(exc)

    wall_time = time.perf_counter() - wall_start
    stats = pstats.Stats(profiler)
    total_time = max(
        cast(_ProfileStats, stats).total_tt,
        *(
            row[3]
            for row in cast(
                dict[tuple[str, int, str], tuple[int, int, float, float, Any]],
                cast(_ProfileStats, stats).stats,
            ).values()
        ),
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
        primitive_calls=cast(_ProfileStats, stats).prim_calls,
        total_calls=cast(_ProfileStats, stats).total_calls,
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
        metadata={
            "schema": "search-profile-v2",
            "latency_instrumented": True,
            "seat_balanced": False,
            "model_seat": model_pid,
            "requested": {
                "num_players": num_players,
                "pimc_worlds": pimc_worlds,
                "profile": asdict(profile),
                "max_model_moves": max_model_moves,
            },
            "effective": {
                "num_players": players,
                "max_turns": game.max_game_length,
                "seeds": plan.seed_metadata(),
                "agents": effective,
            },
            "provenance": provenance,
        },
    )

    match = result_holder.get("match")
    if match is not None:
        model_pid = 0 if game.num_players == 1 else 1
        model_times = [move.elapsed_sec for move in match.moves if move.player_id == model_pid]
        if match.score_eligible:
            run.winner = match.winner
            run.reward_random = None if game.num_players == 1 else match.rewards.get(0)
            run.reward_model = match.rewards.get(model_pid)
        run.turns = match.num_turns
        run.model_moves = len(model_times)
        run.model_avg_ms = statistics.mean(model_times) * 1000.0 if model_times else 0.0
        run.model_p50_ms = percentile(model_times, 0.50) * 1000.0
        run.model_p95_ms = percentile(model_times, 0.95) * 1000.0
        run.model_max_ms = max(model_times) * 1000.0 if model_times else 0.0

    run.metadata["termination_reason"] = (
        (match.terminal_reason or "normal_completion")
        if match is not None and match.terminated_cleanly
        else (match.abort_reason if match is not None else error)
    )
    run.metadata["strength_result"] = match is not None and match.score_eligible
    run.search_stats = serializable_search_stats(model_agent)

    return run


def _run_bounded_profile_match(
    game: Any,
    agents: list[Any],
    *,
    seed: int,
    max_model_moves: int,
    pimc_worlds: int = TOURNAMENT.pimc_worlds,
    observer: MatchObserver | None = None,
) -> MatchResult:
    """Run enough real game flow to time a fixed number of model decisions."""
    if max_model_moves < 1:
        raise ValueError("max_model_moves must be >= 1")
    model_pid = 0 if game.num_players == 1 else 1
    safe_agents = [
        wrap_if_imperfect(
            agent,
            game,
            num_worlds=pimc_worlds,
            seed=seed,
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

    labels = {
        pid: getattr(agent, "label", type(agent).__name__) for pid, agent in enumerate(safe_agents)
    }
    if observer is not None:
        observer.on_match_start(game, game.clone_state(state), labels)
    while not game.is_terminal(state) and turn < game.max_game_length:
        if game.is_chance_node(state):
            action = game.sample_chance_action(state, chance_rng)
            if observer is not None:
                observer.on_chance(game, game.clone_state(state), turn, action)
            game.apply_action(state, action)
            turn += 1
            continue
        player_id = game.current_player(state)
        before = time.perf_counter()
        action = safe_agents[player_id].select_action(game, state)
        elapsed = time.perf_counter() - before
        legal = game.legal_actions(state)
        if action not in legal:
            raise ValueError(f"profiled agent returned illegal action {action!r}")
        if observer is not None:
            observer.on_decision(
                game,
                game.clone_state(state),
                turn,
                player_id,
                action,
                list(legal),
                elapsed,
                safe_agents[player_id].last_search_stats(),
            )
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
    result = MatchResult(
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
        abort_reason=None
        if terminal
        else ("profile_model_move_limit" if model_moves >= max_model_moves else "MaxTurnsExceeded"),
        terminal_reason=game.terminal_reason(state) if terminal else None,
        state_metrics=game.state_metrics(state),
    )

    if observer is not None:
        observer.on_match_end(game, game.clone_state(state), result)
    return result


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

    return cast(dict[str, Any], json_safe(asdict(run)))
