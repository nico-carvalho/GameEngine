"""Evaluation metrics shared by learning-ladder experiments."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from agents.base import Agent
from experiments.match_runner import run_match
from games.four_in_a_row.game import FourInARowGame

AgentFactory = Callable[..., Agent]
GameFactory = Callable[[], FourInARowGame]
DEFAULT_SCORE_BASELINES: tuple[str, ...] = ("random", "heuristic")
FULL_SCORE_BASELINES: tuple[str, ...] = (
    "random",
    "heuristic",
    "heuristic_tuned",
    "mcts_trunc_8_fast",
    "alphabeta",
)
LEARNING_LADDER_NON_PROMOTION_REASON = (
    "learning ladder metrics are educational/non-promotion evidence"
)


def learning_ladder_integrity(*, strict_matches: bool | None = None) -> dict[str, Any]:
    """Return standard integrity metadata for educational RL course outputs."""

    integrity: dict[str, Any] = {
        "scope": "learning_ladder",
        "promotion_eligible": False,
        "reason": LEARNING_LADDER_NON_PROMOTION_REASON,
    }
    if strict_matches is not None:
        integrity["strict"] = bool(strict_matches)
        integrity["strict_reproducible"] = bool(strict_matches)
        integrity["fair_wrapping"] = bool(strict_matches)
    return integrity


def with_learning_ladder_integrity(
    metadata: dict[str, Any] | None = None,
    *,
    strict_matches: bool | None = None,
) -> dict[str, Any]:
    """Attach the course non-promotion integrity block to a metadata payload."""

    payload = dict(metadata or {})
    payload["integrity"] = learning_ladder_integrity(strict_matches=strict_matches)
    return payload


@dataclass(frozen=True)
class ExperimentMetrics:
    model_key: str
    games_trained: int = 0
    unique_states_seen: int = 0
    tactical_accuracy: float | None = None
    policy_top1: float | None = None
    policy_top3: float | None = None
    value_mae: float | None = None
    avg_reward_vs_random: float | None = None
    avg_reward_vs_heuristic: float | None = None
    avg_reward_vs_mcts_trunc_8_fast: float | None = None
    avg_reward_vs_alphabeta: float | None = None
    fixed_opening_results: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    artifact_paths: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HeadToHeadResult:
    games: int
    wins: int
    draws: int
    losses: int
    avg_reward: float
    clean_games: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def draw_rate(self) -> float:
        return self.draws / self.games if self.games else 0.0

    @property
    def loss_rate(self) -> float:
        return self.losses / self.games if self.games else 0.0


def evaluate_head_to_head(
    game_factory: GameFactory,
    candidate_factory: AgentFactory,
    opponent_factory: AgentFactory,
    *,
    games: int = 4,
    max_turns: int = 10_000,
    seed: int | None = None,
) -> HeadToHeadResult:
    """Alternate seats and report W/D/L from the candidate perspective."""

    if games < 1:
        raise ValueError("games must be >= 1")
    wins = 0
    draws = 0
    losses = 0
    clean = 0
    reward_total = 0.0
    for idx in range(games):
        game = game_factory()
        match_seed = None if seed is None else seed + idx
        candidate = _make_agent(
            candidate_factory,
            None if match_seed is None else match_seed + 10_000,
        )
        opponent = _make_agent(
            opponent_factory,
            None if match_seed is None else match_seed + 20_000,
        )
        if idx % 2 == 0:
            agents = [candidate, opponent]
            candidate_seat = 0
        else:
            agents = [opponent, candidate]
            candidate_seat = 1
        result = run_match(
            game,
            agents,
            chance_seed=match_seed,
            strict=True,
            strict_reproducible=True,
            max_turns=max_turns,
        )
        reward = result.rewards.get(candidate_seat, 0.0)
        reward_total += reward
        clean += 1 if result.terminated_cleanly else 0
        if reward > 0.5:
            wins += 1
        elif reward < 0.5:
            losses += 1
        else:
            draws += 1
    return HeadToHeadResult(
        games=games,
        wins=wins,
        draws=draws,
        losses=losses,
        avg_reward=reward_total / games if games else 0.0,
        clean_games=clean,
        metadata={
            "integrity": {
                **learning_ladder_integrity(strict_matches=True),
                "chance_seeded": seed is not None,
            },
        },
    )


def score_agent_against_baselines(
    candidate_factory: AgentFactory,
    *,
    rows: int = 6,
    cols: int = 7,
    connect: int = 4,
    baseline_keys: Sequence[str] = DEFAULT_SCORE_BASELINES,
    games_per_pair: int = 2,
    seed: int | None = None,
    max_turns: int = 10_000,
) -> dict[str, dict[str, Any]]:
    """Score an agent by alternating seats against stable 4IR baselines."""

    if games_per_pair < 1:
        raise ValueError("games_per_pair must be >= 1")
    if not baseline_keys:
        raise ValueError("baseline_keys must not be empty")

    from rl.learn.common.baselines import make_baseline_agent

    def game_factory() -> FourInARowGame:
        return FourInARowGame(rows=rows, cols=cols, connect=connect, seed=seed)

    scores: dict[str, dict[str, Any]] = {}
    for idx, baseline_key in enumerate(baseline_keys):
        result = evaluate_head_to_head(
            game_factory,
            candidate_factory,
            lambda *, seed=None, baseline_key=baseline_key, idx=idx: make_baseline_agent(
                baseline_key,
                game=game_factory(),
                seed=seed if seed is not None else None,
            ),
            games=games_per_pair,
            max_turns=max_turns,
            seed=None if seed is None else seed + idx * 10_000,
        )
        scores[baseline_key] = head_to_head_payload(result)
    return scores


def head_to_head_payload(result: HeadToHeadResult) -> dict[str, Any]:
    payload = asdict(result)
    payload["win_rate"] = result.win_rate
    payload["draw_rate"] = result.draw_rate
    payload["loss_rate"] = result.loss_rate
    return payload


def _make_agent(factory: AgentFactory, seed: int | None) -> Agent:
    try:
        return factory(seed=seed)
    except TypeError:
        return factory()


def policy_topk_accuracy(
    predicted_logits: Sequence[Sequence[float]],
    target_policies: Sequence[Sequence[float]],
    *,
    k: int,
) -> float:
    if k < 1:
        raise ValueError("k must be >= 1")
    if len(predicted_logits) != len(target_policies):
        raise ValueError("predicted_logits and target_policies must have equal length")
    if not predicted_logits:
        return 0.0
    correct = 0
    for logits, target in zip(predicted_logits, target_policies, strict=False):
        if len(logits) != len(target):
            raise ValueError("Each predicted/target policy pair must have equal length")
        if not logits:
            raise ValueError("Policy vectors must not be empty")
        target_action = max(range(len(target)), key=lambda idx: target[idx])
        top = sorted(range(len(logits)), key=lambda idx: logits[idx], reverse=True)[:k]
        if target_action in top:
            correct += 1
    return correct / len(predicted_logits)


def value_mae(predicted: Sequence[float], target: Sequence[float]) -> float:
    if len(predicted) != len(target):
        raise ValueError("predicted and target must have equal length")
    if not predicted:
        return 0.0
    return sum(abs(a - b) for a, b in zip(predicted, target, strict=False)) / len(predicted)
