"""Match execution for the general scoring framework."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from agents.base import Agent
from engine.errors import GameEngineError, IllegalActionError, MaxTurnsExceeded
from engine.game import Game
from experiments.match_runner import run_match
from experiments.scoring_aggregation import ScoreAccumulator, scorecard_gates
from experiments.scoring_types import (
    AgentFactory,
    OpponentScore,
    Scorecard,
    ScoredGame,
    ScoringCase,
    ScoringSuite,
)
from experiments.search_benchmarking import serializable_search_stats
from games.registry import make_game


def score_agent_factories(
    *,
    game_key: str,
    candidate_label: str,
    candidate_factory: AgentFactory,
    opponent_factories: Mapping[str, AgentFactory],
    suite: ScoringSuite,
    cases: Sequence[ScoringCase],
    profile_name: str,
    seed: int,
    num_players: int,
    max_turns: int,
    pimc_worlds: int,
    max_avg_decision_ms: float | None = None,
    max_p95_decision_ms: float | None = None,
    ignored_opponent_keys: Sequence[str] | None = None,
    integrity_metadata: Mapping[str, Any] | None = None,
) -> Scorecard:
    """Score a custom candidate factory against custom opponent factories."""

    if not opponent_factories and num_players != 1:
        raise ValueError("opponent_factories must not be empty")
    overall = ScoreAccumulator()
    opponent_rows: list[OpponentScore] = []

    opponent_items = (
        [("single_player", _unused_opponent_factory)]
        if num_players == 1
        else list(opponent_factories.items())
    )
    for opponent_index, (opponent_key, opponent_factory) in enumerate(opponent_items):
        row, aggregate = score_one_opponent(
            game_key=game_key,
            candidate_label=candidate_label,
            candidate_factory=candidate_factory,
            opponent_key=opponent_key,
            opponent_factory=opponent_factory,
            cases=cases,
            seed=seed + opponent_index * 10_000,
            num_players=num_players,
            max_turns=max_turns,
            pimc_worlds=pimc_worlds,
        )
        opponent_rows.append(row)
        overall.merge(aggregate)

    avg_ms = overall.avg_decision_ms
    avg_reward = overall.avg_reward
    reward_per_ms = avg_reward / avg_ms if avg_ms > 0.0 else None
    effective_avg_cap = (
        max_avg_decision_ms if max_avg_decision_ms is not None else suite.max_avg_decision_ms
    )
    effective_p95_cap = (
        max_p95_decision_ms if max_p95_decision_ms is not None else suite.max_p95_decision_ms
    )
    gates = scorecard_gates(
        clean_game_rate=overall.clean_game_rate,
        avg_reward=avg_reward,
        avg_decision_ms=avg_ms,
        p95_decision_ms=overall.p95_decision_ms,
        suite=suite,
        max_avg_decision_ms=effective_avg_cap,
        max_p95_decision_ms=effective_p95_cap,
    )
    integrity = {
        "fair_wrapping": True,
        "strict": True,
        "strict_reproducible": True,
        "chance_seeded": True,
        "pimc_worlds": pimc_worlds,
        "profile": profile_name,
        "promotion_eligible": suite.name == "promotion" and profile_name != "tiny",
        "diagnostic_models_included": False,
        "single_player": num_players == 1,
    }
    if integrity_metadata:
        integrity.update(dict(integrity_metadata))
    ignored_opponents: list[str] = []
    if num_players == 1:
        ignored_opponents = (
            list(ignored_opponent_keys)
            if ignored_opponent_keys is not None
            else list(opponent_factories.keys())
        )
    return Scorecard(
        game=game_key,
        candidate=candidate_label,
        suite=suite.name,
        profile=profile_name,
        seed=seed,
        num_players=num_players,
        total_games=overall.total_games,
        wins=overall.wins,
        losses=overall.losses,
        draws=overall.draws,
        avg_reward=avg_reward,
        avg_rank=overall.avg_rank,
        top_reward_rate=overall.top_reward_rate,
        clean_game_rate=overall.clean_game_rate,
        avg_decision_ms=avg_ms,
        p95_decision_ms=overall.p95_decision_ms,
        reward_per_avg_decision_ms=reward_per_ms,
        gates=gates,
        opponents=opponent_rows,
        metadata={
            "cases": len(cases),
            "case_keys": [case.key for case in cases],
            "abort_reasons": dict(sorted(overall.abort_reasons.items())),
            "max_turns": max_turns,
            "pimc_worlds": pimc_worlds,
            "ignored_opponents": ignored_opponents,
            "integrity": integrity,
        },
    )


def _unused_opponent_factory(game: Game, seed: int) -> Agent:
    raise RuntimeError("single-player scoring must not build opponent agents")


def score_one_opponent(
    *,
    game_key: str,
    candidate_label: str,
    candidate_factory: AgentFactory,
    opponent_key: str,
    opponent_factory: AgentFactory,
    cases: Sequence[ScoringCase],
    seed: int,
    num_players: int,
    max_turns: int,
    pimc_worlds: int,
) -> tuple[OpponentScore, ScoreAccumulator]:
    """Score candidate against one opponent that fills every non-candidate seat."""

    aggregate = ScoreAccumulator()
    games_detail: list[ScoredGame] = []
    last_search_stats: dict[str, Any] = {}

    for case in cases:
        match_seed = seed + case.index
        for candidate_seat in range(num_players):
            game = make_game(game_key, num_players=num_players, seed=match_seed)
            initial_state = case.build_initial_state(game)
            agents, candidate = build_seated_agents(
                game=game,
                candidate_seat=candidate_seat,
                candidate_factory=candidate_factory,
                opponent_factory=opponent_factory,
                seed=match_seed,
            )
            scored = run_scored_match(
                game=game,
                agents=agents,
                candidate_seat=candidate_seat,
                case=case,
                chance_seed=match_seed,
                max_turns=max_turns,
                pimc_worlds=pimc_worlds,
                initial_state=initial_state,
            )
            aggregate.record(
                reward=scored.candidate_reward,
                outcome=candidate_outcome(scored, candidate_seat),
                rank=scored.candidate_rank,
                top_reward=scored.candidate_top_reward,
                clean=scored.clean,
                decision_times=scored.metadata.get("decision_times_sec", []),
                abort_reason=scored.abort_reason,
            )
            stats = serializable_search_stats(candidate)
            if stats:
                last_search_stats = stats
            games_detail.append(scored.without_private_metadata())

    row = OpponentScore(
        opponent=opponent_key,
        candidate=candidate_label,
        total_games=aggregate.total_games,
        wins=aggregate.wins,
        losses=aggregate.losses,
        draws=aggregate.draws,
        avg_reward=aggregate.avg_reward,
        avg_rank=aggregate.avg_rank,
        top_reward_rate=aggregate.top_reward_rate,
        clean_game_rate=aggregate.clean_game_rate,
        avg_decision_ms=aggregate.avg_decision_ms,
        p95_decision_ms=aggregate.p95_decision_ms,
        abort_reasons=dict(sorted(aggregate.abort_reasons.items())),
        last_search_stats=last_search_stats,
        games=games_detail,
    )
    return row, aggregate


def build_seated_agents(
    *,
    game: Game,
    candidate_seat: int,
    candidate_factory: AgentFactory,
    opponent_factory: AgentFactory,
    seed: int,
) -> tuple[list[Agent], Agent]:
    """Create one candidate and one opponent agent per remaining seat."""

    agents: list[Agent] = []
    candidate: Agent | None = None
    for seat in range(game.num_players):
        if seat == candidate_seat:
            candidate = candidate_factory(game, seed + 10_000 + seat)
            agents.append(candidate)
        else:
            agents.append(opponent_factory(game, seed + 20_000 + seat))
    assert candidate is not None
    return agents, candidate


def run_scored_match(
    *,
    game: Game,
    agents: Sequence[Agent],
    candidate_seat: int,
    case: ScoringCase,
    chance_seed: int,
    max_turns: int,
    pimc_worlds: int,
    initial_state: Any | None,
) -> _ScoredGameWithMetadata:
    try:
        result = run_match(
            game,
            agents,
            chance_seed=chance_seed,
            strict=True,
            strict_reproducible=True,
            pimc_worlds=pimc_worlds,
            max_turns=max_turns,
            initial_state=initial_state,
        )
    except GameEngineError as exc:
        rewards = rewards_for_framework_error(exc, candidate_seat, game.num_players)
        reward = rewards.get(candidate_seat, 0.0)
        return _ScoredGameWithMetadata(
            seed=chance_seed,
            candidate_seat=candidate_seat,
            opening=case.opening,
            opening_moves=list(case.opening_moves),
            winner=winner_from_rewards(rewards),
            turns=exc.max_turns if isinstance(exc, MaxTurnsExceeded) else 0,
            rewards=rewards,
            candidate_reward=reward,
            candidate_rank=candidate_rank_from_rewards(rewards, candidate_seat),
            candidate_top_reward=candidate_has_top_reward(rewards, candidate_seat),
            clean=False,
            abort_reason=type(exc).__name__,
            error=framework_error_message(exc, game.num_players),
            metadata={"decision_times_sec": []},
        )

    decision_times = [move.elapsed_sec for move in result.moves if move.player_id == candidate_seat]
    rewards = dict(result.rewards)
    reward = rewards.get(candidate_seat, 0.0)
    return _ScoredGameWithMetadata(
        seed=chance_seed,
        candidate_seat=candidate_seat,
        opening=case.opening,
        opening_moves=list(case.opening_moves),
        winner=result.winner,
        turns=result.num_turns,
        rewards=rewards,
        candidate_reward=reward,
        candidate_rank=candidate_rank_from_rewards(rewards, candidate_seat),
        candidate_top_reward=candidate_has_top_reward(rewards, candidate_seat),
        clean=result.terminated_cleanly,
        abort_reason=result.abort_reason,
        metadata={"decision_times_sec": decision_times},
    )


@dataclass(frozen=True)
class _ScoredGameWithMetadata(ScoredGame):
    metadata: dict[str, Any] = field(default_factory=dict)

    def without_private_metadata(self) -> ScoredGame:
        data = asdict(self)
        data.pop("metadata", None)
        return ScoredGame(**data)


def candidate_outcome(scored: ScoredGame, candidate_seat: int) -> str:
    if len(scored.rewards) == 1:
        return "win" if scored.rewards.get(candidate_seat, 0.0) > 0.0 else "loss"
    if scored.winner == candidate_seat:
        return "win"
    if scored.winner is None:
        return "draw"
    return "loss"


def reward_for_framework_error(exc: GameEngineError, candidate_seat: int) -> float:
    if isinstance(exc, IllegalActionError):
        return 0.0 if exc.player_id == candidate_seat else 1.0
    return 0.0


def framework_error_message(exc: GameEngineError, num_players: int) -> str:
    if isinstance(exc, MaxTurnsExceeded) and num_players == 1:
        return f"Turn cap reached after {exc.max_turns} moves; scored as a single-player loss."
    return str(exc)


def rewards_for_framework_error(
    exc: GameEngineError,
    candidate_seat: int,
    num_players: int,
) -> dict[int, float]:
    rewards = {pid: 0.0 for pid in range(num_players)}
    if isinstance(exc, IllegalActionError) and exc.player_id != candidate_seat:
        rewards[candidate_seat] = 1.0
        return rewards
    for pid in rewards:
        rewards[pid] = 0.0 if pid == candidate_seat else 1.0
    return rewards


def winner_from_rewards(rewards: Mapping[int, float]) -> int | None:
    if not rewards:
        return None
    max_reward = max(rewards.values())
    if len(rewards) == 1 and max_reward <= 0.0:
        return None
    winners = [pid for pid, reward in rewards.items() if reward == max_reward]
    return winners[0] if len(winners) == 1 else None


def candidate_rank_from_rewards(
    rewards: Mapping[int, float],
    candidate_seat: int,
) -> float:
    if not rewards:
        return 0.0
    candidate_reward = rewards.get(candidate_seat, 0.0)
    better_count = sum(1 for reward in rewards.values() if reward > candidate_reward)
    equal_count = sum(1 for reward in rewards.values() if reward == candidate_reward)
    if equal_count == 0:
        return float(len(rewards))
    return better_count + (equal_count + 1) / 2.0


def candidate_has_top_reward(
    rewards: Mapping[int, float],
    candidate_seat: int,
) -> bool:
    if not rewards:
        return False
    if len(rewards) == 1:
        return rewards.get(candidate_seat, 0.0) > 0.0
    return rewards.get(candidate_seat, 0.0) == max(rewards.values())


__all__ = [
    "build_seated_agents",
    "candidate_has_top_reward",
    "candidate_outcome",
    "candidate_rank_from_rewards",
    "framework_error_message",
    "reward_for_framework_error",
    "rewards_for_framework_error",
    "run_scored_match",
    "score_agent_factories",
    "score_one_opponent",
    "winner_from_rewards",
]
