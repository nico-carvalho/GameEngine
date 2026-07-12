"""Reusable fair-search benchmark runners.

The CLI should only parse arguments and write artifacts. Match execution,
aggregation, and model-vs-random matrix construction live here so profiling,
tests, notebooks, and future tuning scripts all consume the same benchmark
path.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from agents.random_agent import RandomAgent
from engine.environment import MatchResult
from engine.errors import MaxTurnsExceeded
from experiments.evaluation_metrics import win_rate_confidence_interval
from experiments.match_metrics import MatchMetrics
from experiments.match_runner import run_match
from experiments.search_benchmarking import (
    MATRIX_PROFILES,
    SearchBenchmarkProfile,
    alphabeta_depth_for_profile,
    build_search_benchmark_agent,
    diagnostic_models_in,
    serializable_search_stats,
)
from games.registry import get_game_spec, make_game


@dataclass
class FairAgentMetrics(MatchMetrics):
    """Aggregated per-agent benchmark metrics."""

    pass


def _make_default_game(game_key: str, seed: int | None) -> Any:
    spec = get_game_spec(game_key)
    return make_game(game_key, num_players=spec.default_players, seed=seed)


def _single_player_loss_result(game: Any, max_turns: int) -> MatchResult:
    return MatchResult(
        game_name=game.name,
        rewards={0: 0.0},
        num_turns=max_turns,
        terminated_cleanly=False,
        abort_reason="MaxTurnsExceeded",
    )


def _run_single_player_match(
    *,
    game: Any,
    agent: Any,
    chance_seed: int,
    pimc_worlds: int,
    max_turns: int,
    initial_state: Any | None = None,
) -> MatchResult:
    try:
        return run_match(
            game,
            [agent],
            chance_seed=chance_seed,
            strict=True,
            strict_reproducible=True,
            pimc_worlds=pimc_worlds,
            max_turns=max_turns,
            initial_state=initial_state,
        )
    except MaxTurnsExceeded:
        return _single_player_loss_result(game, max_turns)


def mcts_pair_agents(
    *,
    game: Any,
    iterations: int,
    time_limit_sec: float | None,
    seed: int,
) -> list[Any]:
    """Build the canonical MCTS vs IS-PUCT fair-search pair."""

    profile = SearchBenchmarkProfile(
        name="pair",
        games=1,
        mcts_iterations=iterations,
        alphabeta_depth_offset=0,
        belief_worlds=1,
        rollout_truncation_depth=-1,
        mcts_time_limit_sec=time_limit_sec,
    )
    return [
        build_search_benchmark_agent(
            "mcts",
            game=game,
            profile=profile,
            seed=seed,
        ),
        build_search_benchmark_agent(
            "is_puct",
            game=game,
            profile=profile,
            seed=seed + 10_000,
        ),
    ]


def alphabeta_pair_agents(
    *,
    game: Any,
    depth: int,
    belief_worlds: int,
    seed: int,
) -> list[Any]:
    """Build the canonical AlphaBeta vs BeliefAlphaBeta fair-search pair."""

    profile = SearchBenchmarkProfile(
        name="pair",
        games=1,
        mcts_iterations=1,
        alphabeta_depth_offset=0,
        belief_worlds=belief_worlds,
        rollout_truncation_depth=-1,
    )
    return [
        build_search_benchmark_agent(
            "alphabeta",
            game=game,
            profile=profile,
            depth=depth,
            seed=seed,
        ),
        build_search_benchmark_agent(
            "belief_alphabeta",
            game=game,
            profile=profile,
            depth=depth,
            seed=seed + 20_000,
        ),
    ]


def run_fair_benchmark(
    *,
    game_key: str,
    matchup: str,
    games: int,
    seed: int | None,
    mcts_iterations: int,
    mcts_time_limit_sec: float | None,
    alphabeta_depth: int | None,
    belief_worlds: int,
    pimc_worlds: int,
    max_turns: int,
    verbose: bool = True,
) -> dict[str, FairAgentMetrics]:
    """Run one fair benchmark matchup and return aggregate metrics."""

    if games < 1:
        raise ValueError("games must be >= 1")
    if belief_worlds < 1:
        raise ValueError("belief_worlds must be >= 1")
    if pimc_worlds < 1:
        raise ValueError("pimc_worlds must be >= 1")

    master_seed = 0 if seed is None else seed
    probe_game = _make_default_game(game_key, master_seed)
    depth = alphabeta_depth or probe_game.recommended_alphabeta_depth()

    if matchup == "mcts":

        def make_agents(seed_value: int) -> list[Any]:
            return mcts_pair_agents(
                game=probe_game,
                iterations=mcts_iterations,
                time_limit_sec=mcts_time_limit_sec,
                seed=seed_value,
            )
    elif matchup == "alphabeta":

        def make_agents(seed_value: int) -> list[Any]:
            return alphabeta_pair_agents(
                game=probe_game,
                depth=depth,
                belief_worlds=belief_worlds,
                seed=seed_value,
            )
    else:
        raise ValueError(f"unknown matchup: {matchup}")

    labels = [agent.label for agent in make_agents(master_seed)]
    metrics = {label: FairAgentMetrics(label=label) for label in labels}

    for game_index in range(games):
        match_seed = master_seed + game_index
        game = _make_default_game(game_key, match_seed)
        agents = make_agents(match_seed)
        if game.num_players == 1:
            for label, agent in zip(labels, agents):
                run_game = _make_default_game(game_key, match_seed)
                result = _run_single_player_match(
                    game=run_game,
                    agent=agent,
                    chance_seed=match_seed,
                    pimc_worlds=pimc_worlds,
                    max_turns=max_turns,
                )
                metrics[label].record_match_result(result, 0)
                if verbose:
                    print(
                        f"  {matchup} game {game_index + 1}/{games} "
                        f"{label}: turns={result.num_turns} "
                        f"rewards={result.rewards}"
                    )
        else:
            result = run_match(
                game,
                agents,
                chance_seed=match_seed,
                strict=True,
                strict_reproducible=True,
                pimc_worlds=pimc_worlds,
                max_turns=max_turns,
            )

            for player_id, label in enumerate(labels):
                metrics[label].record_match_result(result, player_id)

            if verbose:
                print(
                    f"  {matchup} game {game_index + 1}/{games}: "
                    f"turns={result.num_turns} rewards={result.rewards}"
                )

    if verbose:
        print(f"\nFair Search Benchmark ({probe_game.name}, {matchup})")
        print("-" * 72)
        print(f"pimc_worlds={pimc_worlds} max_turns={max_turns}")
        for label in labels:
            print(f"  {metrics[label].summary()}")

    return metrics


def run_model_vs_random_cell(
    *,
    game_key: str,
    model_key: str,
    profile: SearchBenchmarkProfile,
    seed: int,
    max_turns: int,
    pimc_worlds: int,
    rl_checkpoint_dir: str = "checkpoints",
) -> dict[str, Any]:
    """Run one Random-vs-model matrix cell."""

    probe_game = _make_default_game(game_key, seed)
    depth = alphabeta_depth_for_profile(probe_game, profile)
    metric = MatchMetrics(label=model_key)
    turns = 0
    last_stats: dict[str, Any] = {}

    for game_index in range(profile.games):
        match_seed = seed + game_index
        game = _make_default_game(game_key, match_seed)
        model = build_search_benchmark_agent(
            model_key,
            game=game,
            profile=profile,
            depth=depth,
            seed=match_seed + 10_000,
            rl_checkpoint_dir=rl_checkpoint_dir,
        )
        if game.num_players == 1:
            result = _run_single_player_match(
                game=game,
                agent=model,
                chance_seed=match_seed,
                pimc_worlds=pimc_worlds,
                max_turns=max_turns,
            )
            metric.record_match_result(result, 0)
        else:
            result = run_match(
                game,
                [RandomAgent(seed=match_seed), model],
                chance_seed=match_seed,
                strict=True,
                strict_reproducible=True,
                pimc_worlds=pimc_worlds,
                max_turns=max_turns,
            )
            metric.record_match_result(result, 1)
        turns += result.num_turns
        search_stats = serializable_search_stats(model)
        if search_stats:
            last_stats = search_stats["extra"]

    return {
        "profile": profile.name,
        "game": game_key,
        "model": model_key,
        "games": profile.games,
        "wins": metric.wins,
        "losses": metric.losses,
        "draws": metric.draws,
        "avg_reward": metric.avg_reward,
        "avg_turns": turns / profile.games,
        "avg_decision_ms": metric.avg_decision_ms,
        "p95_decision_ms": metric.p95_decision_ms,
        "last_search_stats": last_stats,
        "metadata": {
            "integrity": _benchmark_integrity(
                profile=profile,
                model_keys=[model_key],
                pimc_worlds=pimc_worlds,
            )
        },
    }


def _empty_pair_metrics(model_key: str) -> MatchMetrics:
    return MatchMetrics(label=model_key)


def _pair_metrics_summary(metrics: MatchMetrics, games: int) -> dict[str, Any]:
    ci_low, ci_high = win_rate_confidence_interval(metrics.wins, games)
    return {
        "model": metrics.label,
        "wins": metrics.wins,
        "losses": metrics.losses,
        "draws": metrics.draws,
        "win_rate": metrics.win_rate,
        "win_rate_95_ci": [ci_low, ci_high],
        "avg_reward": metrics.avg_reward,
        "avg_decision_ms": metrics.avg_decision_ms,
        "p50_decision_ms": metrics.p50_decision_ms,
        "p95_decision_ms": metrics.p95_decision_ms,
        "max_decision_ms": metrics.max_decision_ms,
    }


def _load_openings(
    game_key: str,
    opening_suite: str | None,
    opening_limit: int | None,
) -> list[Any] | None:
    if opening_suite is None:
        return None
    if game_key != "four_in_a_row":
        raise ValueError("--opening-suite is currently implemented for four_in_a_row only")
    from games.four_in_a_row.openings import get_opening_suite

    openings = list(get_opening_suite(opening_suite))
    if opening_limit is not None:
        if opening_limit < 1:
            raise ValueError("opening_limit must be >= 1")
        openings = openings[:opening_limit]
    return openings


def run_paired_model_cell(
    *,
    game_key: str,
    model_a: str,
    model_b: str,
    profile: SearchBenchmarkProfile,
    seed: int,
    max_turns: int,
    pimc_worlds: int,
    base_games: int,
    rl_checkpoint_dir: str = "checkpoints",
    opening_suite: str | None = None,
    opening_limit: int | None = None,
) -> dict[str, Any]:
    """Run one paired, seat-swapped model-vs-model benchmark cell."""

    if base_games < 1:
        raise ValueError("base_games must be >= 1")

    probe_game = _make_default_game(game_key, seed)
    depth = alphabeta_depth_for_profile(probe_game, profile)
    metrics = {
        model_a: _empty_pair_metrics(model_a),
        model_b: _empty_pair_metrics(model_b),
    }
    total_turns = 0
    games_detail: list[dict[str, Any]] = []
    last_stats: dict[str, dict[str, Any]] = {}
    openings = _load_openings(game_key, opening_suite, opening_limit)
    cases = (
        [(idx, opening) for idx, opening in enumerate(openings)]
        if openings is not None
        else [(idx, None) for idx in range(base_games)]
    )

    for game_index, opening in cases:
        match_seed = seed + game_index
        if probe_game.num_players == 1:
            for model_key, model_seed_offset in (
                (model_a, 10_000),
                (model_b, 20_000),
            ):
                game = _make_default_game(game_key, match_seed)
                initial_state = opening.build_state(game) if opening is not None else None
                agent = build_search_benchmark_agent(
                    model_key,
                    game=game,
                    profile=profile,
                    depth=depth,
                    seed=match_seed + model_seed_offset,
                    rl_checkpoint_dir=rl_checkpoint_dir,
                )
                result = _run_single_player_match(
                    game=game,
                    agent=agent,
                    chance_seed=match_seed,
                    pimc_worlds=pimc_worlds,
                    max_turns=max_turns,
                    initial_state=initial_state,
                )
                total_turns += result.num_turns
                games_detail.append(
                    {
                        "seed": match_seed,
                        "model": model_key,
                        "seat_a": None,
                        "opening": opening.key if opening is not None else None,
                        "opening_moves": (list(opening.moves) if opening is not None else []),
                        "winner": result.winner,
                        "turns": result.num_turns,
                        "rewards": dict(result.rewards),
                    }
                )
                metrics[model_key].record_match_result(result, 0)
                stats = serializable_search_stats(agent)
                if stats:
                    last_stats[model_key] = stats["extra"]
            continue

        for seat_a in (0, 1):
            game = _make_default_game(game_key, match_seed)
            initial_state = opening.build_state(game) if opening is not None else None
            seed_a = match_seed + 10_000 + seat_a
            seed_b = match_seed + 20_000 + seat_a
            agent_a = build_search_benchmark_agent(
                model_a,
                game=game,
                profile=profile,
                depth=depth,
                seed=seed_a,
                rl_checkpoint_dir=rl_checkpoint_dir,
            )
            agent_b = build_search_benchmark_agent(
                model_b,
                game=game,
                profile=profile,
                depth=depth,
                seed=seed_b,
                rl_checkpoint_dir=rl_checkpoint_dir,
            )
            agents = [agent_a, agent_b] if seat_a == 0 else [agent_b, agent_a]
            seat_by_model = {
                model_a: seat_a,
                model_b: 1 - seat_a,
            }
            result = run_match(
                game,
                agents,
                chance_seed=match_seed,
                strict=True,
                strict_reproducible=True,
                pimc_worlds=pimc_worlds,
                max_turns=max_turns,
                initial_state=initial_state,
            )
            total_turns += result.num_turns
            games_detail.append(
                {
                    "seed": match_seed,
                    "seat_a": seat_a,
                    "opening": opening.key if opening is not None else None,
                    "opening_moves": list(opening.moves) if opening is not None else [],
                    "winner": result.winner,
                    "turns": result.num_turns,
                    "rewards": dict(result.rewards),
                }
            )
            for model_key in (model_a, model_b):
                seat = seat_by_model[model_key]
                metric = metrics[model_key]
                metric.record_match_result(result, seat)

            stats_a = serializable_search_stats(agent_a)
            stats_b = serializable_search_stats(agent_b)
            if stats_a:
                last_stats[model_a] = stats_a["extra"]
            if stats_b:
                last_stats[model_b] = stats_b["extra"]

    case_count = len(cases)
    total_games = len(games_detail)
    summary_a = _pair_metrics_summary(metrics[model_a], total_games)
    summary_b = _pair_metrics_summary(metrics[model_b], total_games)
    return {
        "profile": profile.name,
        "game": game_key,
        "model_a": model_a,
        "model_b": model_b,
        "base_games": case_count,
        "opening_suite": opening_suite,
        "total_games": total_games,
        "avg_turns": total_turns / total_games,
        "a": summary_a,
        "b": summary_b,
        "last_search_stats": last_stats,
        "games": games_detail,
        "metadata": {
            "integrity": _benchmark_integrity(
                profile=profile,
                model_keys=[model_a, model_b],
                pimc_worlds=pimc_worlds,
            )
        },
    }


def run_paired_benchmark_matrix(
    *,
    game_keys: list[str],
    model_pairs: list[tuple[str, str]],
    profile_names: list[str],
    seed: int | None,
    max_turns: int,
    pimc_worlds: int,
    games_per_pair: int,
    rl_checkpoint_dir: str = "checkpoints",
    opening_suite: str | None = None,
    opening_limit: int | None = None,
    shared_pair_seeds: bool = False,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Run paired, seat-swapped model-vs-model benchmarks."""

    if games_per_pair < 1:
        raise ValueError("games_per_pair must be >= 1")

    master_seed = 0 if seed is None else seed
    rows: list[dict[str, Any]] = []
    for profile_name in profile_names:
        profile = MATRIX_PROFILES[profile_name]
        for game_key in game_keys:
            for pair_index, (model_a, model_b) in enumerate(model_pairs):
                pair_seed = (
                    master_seed
                    if shared_pair_seeds or opening_suite is not None
                    else master_seed + pair_index * 1000
                )
                row = run_paired_model_cell(
                    game_key=game_key,
                    model_a=model_a,
                    model_b=model_b,
                    profile=profile,
                    seed=pair_seed,
                    max_turns=max_turns,
                    pimc_worlds=pimc_worlds,
                    base_games=games_per_pair,
                    rl_checkpoint_dir=rl_checkpoint_dir,
                    opening_suite=opening_suite,
                    opening_limit=opening_limit,
                )
                rows.append(row)
                if verbose:
                    a = row["a"]
                    b = row["b"]
                    print(
                        f"{profile.name:7s} {game_key:16s} "
                        f"{model_a:16s} vs {model_b:16s} "
                        f"A={a['avg_reward']:.3f} "
                        f"({a['wins']}/{a['losses']}/{a['draws']}) "
                        f"{a['avg_decision_ms']:.1f}ms | "
                        f"B={b['avg_reward']:.3f} "
                        f"({b['wins']}/{b['losses']}/{b['draws']}) "
                        f"{b['avg_decision_ms']:.1f}ms"
                    )
    return rows


def run_benchmark_matrix(
    *,
    game_keys: list[str],
    model_keys: list[str],
    profile_names: list[str],
    seed: int | None,
    max_turns: int,
    pimc_worlds: int,
    games_per_cell: int | None = None,
    rl_checkpoint_dir: str = "checkpoints",
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Run Random-vs-model fair benchmarks over games/models/profiles."""

    if games_per_cell is not None and games_per_cell < 1:
        raise ValueError("games_per_cell must be >= 1")

    master_seed = 0 if seed is None else seed
    rows: list[dict[str, Any]] = []
    for profile_name in profile_names:
        profile = MATRIX_PROFILES[profile_name]
        if games_per_cell is not None:
            profile = replace(profile, games=games_per_cell)
        for game_key in game_keys:
            for model_key in model_keys:
                row = run_model_vs_random_cell(
                    game_key=game_key,
                    model_key=model_key,
                    profile=profile,
                    seed=master_seed,
                    max_turns=max_turns,
                    pimc_worlds=pimc_worlds,
                    rl_checkpoint_dir=rl_checkpoint_dir,
                )
                rows.append(row)
                if verbose:
                    print(
                        f"{profile.name:7s} {game_key:16s} {model_key:16s} "
                        f"reward={row['avg_reward']:.3f} "
                        f"avg={row['avg_decision_ms']:.1f}ms "
                        f"p95={row['p95_decision_ms']:.1f}ms"
                    )
    return rows


def _benchmark_integrity(
    *,
    profile: SearchBenchmarkProfile,
    model_keys: list[str],
    pimc_worlds: int,
) -> dict[str, Any]:
    diagnostic = diagnostic_models_in(tuple(model_keys))
    return {
        "fair_wrapping": True,
        "strict": True,
        "strict_reproducible": True,
        "chance_seeded": True,
        "pimc_worlds": pimc_worlds,
        "profile": profile.name,
        "diagnostic_models_included": bool(diagnostic),
        "diagnostic_models": diagnostic,
        "promotion_eligible": profile.name != "tiny" and not diagnostic,
    }
