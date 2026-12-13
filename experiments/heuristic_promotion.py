"""Promotion helper for config-backed heuristic weights."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agents.defaults import _code_default_heuristic_weights, make_heuristic
from engine.config_registry import ConfigEntry, ConfigRegistry
from engine.seeds import derive_seed
from experiments.scoring import AgentFactory, ScoringSuite, get_scoring_suite, score_agent_factories
from experiments.scoring_suites import build_scoring_cases
from experiments.search_benchmarking import MATRIX_PROFILES
from games.registry import get_game_spec


@dataclass(frozen=True)
class HeuristicPromotionResult:
    game: str
    candidate_version: int
    promoted: bool
    reason: str
    candidate_scorecard: dict[str, Any]
    previous_best_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "game": self.game,
            "candidate_version": self.candidate_version,
            "promoted": self.promoted,
            "reason": self.reason,
            "previous_best_version": self.previous_best_version,
            "candidate_scorecard": self.candidate_scorecard,
        }


def promotion_suite(game_key: str, suite_name: str) -> ScoringSuite:
    suite = get_scoring_suite(suite_name)
    if game_key == "four_in_a_row" and suite_name == "promotion":
        return replace(suite, opening_suite="heuristic_final_v2", games_per_opponent=1)
    if suite_name == "promotion" and game_key != "checkers":
        return replace(suite, games_per_opponent=64)
    return suite


def _traceable_schedule(meta: dict[str, Any], seed: int) -> bool:
    fields = (
        "fitness_seed",
        "generations",
        "games_per_eval",
        "seed_batch_stride",
        "validation_games",
        "validation_seed",
    )
    return (
        meta.get("schedule") == "tuning-v2"
        and all(type(meta.get(key)) is int for key in fields)
        and meta["fitness_seed"] == seed
        and min(meta["generations"], meta["validation_games"], meta["seed_batch_stride"]) >= 0
        and meta["games_per_eval"] > 0
    )


def _gain_evidence(gains: list[float], *, solo: bool) -> dict[str, Any]:
    """Two-sided 95% Hoeffding interval for independent bounded block means.

    Each block is a paired solo difference or a complete seat rotation centered
    at 0.5. The denominator includes ties. Never condition the mean on winning.
    """
    informative = sum(x != 0 for x in gains)
    mean = statistics.fmean(gains) if gains else None
    limit = 1.0 if solo else 0.5
    low = high = None
    if mean is not None and informative >= 8:
        radius = 2 * limit * math.sqrt(math.log(40) / (2 * len(gains)))
        low, high = max(-limit, mean - radius), min(limit, mean + radius)
    return {
        "independent_blocks": len(gains),
        "informative_blocks": informative,
        "gain": mean,
        "gain_95_ci": [low, high],
        "interval_method": "two-sided Hoeffding, 95%, at least 8 nonzero blocks",
    }


def reserved_deals(game_key: str, suite_name: str, seed: int) -> set[int]:
    """Final comparison has one incumbent, at opponent index zero."""
    cases = build_scoring_cases(game_key, promotion_suite(game_key, suite_name))
    opponent = derive_seed(seed, "score:v2:opponent:0")
    return {derive_seed(opponent, f"deal:{case.index}") for case in cases}


def check_tuning_schedule(meta: dict[str, Any], final: set[int]) -> None:
    validation = {
        derive_seed(meta["validation_seed"], f"validation:v2:{index}")
        for index in range(meta.get("validation_games", 0))
    }
    start: int = meta["fitness_seed"] * 10_000
    stride: int = meta["seed_batch_stride"]
    generations: int = meta["generations"]
    count: int = meta["games_per_eval"]

    def trained(deal: int) -> bool:
        offset = deal - start
        generation = min(offset // stride, generations) if stride else 0
        return offset >= 0 and offset - generation * stride < count

    if validation & final or any(trained(deal) for deal in validation | final):
        raise ValueError("overlap between fitness, validation and promotion deals")


def promote_heuristic_config_if_better(
    *,
    game_key: str,
    candidate: ConfigEntry,
    config_dir: str = "configs",
    suite_name: str = "promotion",
    profile_name: str = "default",
    seed: int = 0,
    max_turns: int = 10_000,
    pimc_worlds: int = 1,
    output_json: str | Path | None = None,
) -> HeuristicPromotionResult:
    """Promote ``candidate`` to ``best_model.json`` if it beats current best."""

    registry = ConfigRegistry(base_dir=config_dir)
    snapshot = registry.load(game_key, "heuristic", version=candidate.version)
    if snapshot.to_dict() != candidate.to_dict():
        raise ValueError("candidate differs from selected registry")
    candidate = snapshot
    traceable = _traceable_schedule(candidate.metadata, seed)
    suite = promotion_suite(game_key, suite_name)
    if traceable:
        check_tuning_schedule(candidate.metadata, reserved_deals(game_key, suite_name, seed))
    elif game_key != "four_in_a_row":
        # Keep the short legacy comparison available strictly as a diagnostic.
        suite = get_scoring_suite(suite_name)
    if profile_name not in MATRIX_PROFILES:
        raise ValueError(f"Unknown promotion scoring profile: {profile_name}")
    try:
        previous_best = registry.load_best(game_key, "heuristic")
    except FileNotFoundError:
        previous_best = None

    solo = get_game_spec(game_key).default_players == 1
    incumbent = previous_best or ConfigEntry(
        game_key, "heuristic", 0, _code_default_heuristic_weights("solitaire" if solo else game_key)
    )
    scorecard = _score_candidate_vs_best(
        game_key=game_key,
        candidate=candidate,
        previous_best=incumbent,
        suite=suite,
        profile_name=profile_name,
        seed=seed,
        max_turns=max_turns,
        pimc_worlds=pimc_worlds,
    )
    all_games = [g for row in scorecard["opponents"] for g in row["games"]]
    meta = scorecard["metadata"]
    integrity = meta["integrity"]
    integrity["promotion_protocol"] = "bounded-pairs-v3"
    integrity["schedule_verified"] = traceable
    integrity["promotion_eligible"] = bool(traceable and integrity["promotion_eligible"])
    if traceable:
        actual = {g["seed"] for g in all_games}
        if actual != reserved_deals(game_key, suite_name, seed):
            raise ValueError("scored deals differ from reserved promotion schedule")
    if solo:
        paired = meta["paired_comparison"]
    else:
        blocks = _comparison_blocks(game_key, all_games, get_game_spec(game_key).default_players)
        paired = _gain_evidence([statistics.fmean(row) for row in blocks.values()], solo=False)
        paired["complete"] = len(blocks) == meta["cases"]
        meta["paired_comparison"] = paired
    low = paired["gain_95_ci"][0]
    promoted = bool(
        scorecard["passed"]
        and integrity["promotion_eligible"]
        and paired["complete"]
        and low is not None
        and low > 0
    )
    reason = (
        "candidate beat measured incumbent"
        if promoted
        else "unverified tuning schedule or changed promotion seed"
        if not traceable
        else "paired incumbent comparison did not qualify"
    )

    scorecard["metadata"]["candidate_sha256"] = _fingerprint(candidate.params)
    scorecard["metadata"]["incumbent_sha256"] = _fingerprint(incumbent.params)
    result = HeuristicPromotionResult(
        game=game_key,
        candidate_version=candidate.version,
        previous_best_version=previous_best.version if previous_best else None,
        promoted=promoted,
        reason=reason,
        candidate_scorecard=scorecard,
    )
    if promoted:
        registry.mark_best(
            game_key,
            "heuristic",
            version=candidate.version,
            expected=(candidate, previous_best),
            metadata_update={
                "best_model": True,
                "best_promotion": result.to_dict(),
            },
        )
    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result


def _score_candidate_vs_best(
    *,
    game_key: str,
    candidate: ConfigEntry,
    previous_best: ConfigEntry,
    suite: ScoringSuite,
    profile_name: str,
    seed: int,
    max_turns: int,
    pimc_worlds: int,
) -> dict[str, Any]:
    candidate_factory = _heuristic_factory(candidate.params, "Candidate Heuristic")
    best_factory = _heuristic_factory(previous_best.params, "Best Heuristic")
    scorecard = score_agent_factories(
        game_key=game_key,
        candidate_label=f"heuristic_v{candidate.version:03d}",
        candidate_factory=candidate_factory,
        opponent_factories={
            (
                f"best_v{previous_best.version:03d}" if previous_best.version else "heuristic"
            ): best_factory
        },
        suite=suite,
        profile_name=profile_name,
        seed=seed,
        max_turns=max_turns,
        pimc_worlds=pimc_worlds,
    )
    payload = scorecard.to_dict()
    if get_game_spec(game_key).default_players == 1:
        incumbent = score_agent_factories(
            game_key=game_key,
            candidate_label=f"incumbent_v{previous_best.version:03d}",
            candidate_factory=best_factory,
            opponent_factories={},
            suite=suite,
            profile_name=profile_name,
            seed=seed,
            max_turns=max_turns,
            pimc_worlds=pimc_worlds,
        ).to_dict()
        candidate_games = [g for row in payload["opponents"] for g in row["games"]]
        incumbent_games = [g for row in incumbent["opponents"] for g in row["games"]]
        reference = {(g["seed"], g["opening"]): g for g in incumbent_games}
        pairs = []
        for game in candidate_games:
            other = reference.get((game["seed"], game["opening"]))
            pairs.append(
                {
                    "seed": game["seed"],
                    "candidate": game,
                    "incumbent": other,
                    "eligible": bool(other and game["score_eligible"] and other["score_eligible"]),
                    "gain": game["candidate_reward"] - other["candidate_reward"] if other else None,
                }
            )
        gains = [p["gain"] for p in pairs if p["eligible"]]
        payload["metadata"]["paired_comparison"] = {
            "version": 2,
            "criterion": "complete pairs and positive 95% lower gain bound",
            **_gain_evidence(gains, solo=True),
            "cutoff_policy": "inconclusive if any required pair is incomplete",
            "complete": bool(reference)
            and len(reference)
            == len({p["seed"] for p in pairs})
            == len(gains)
            == len(pairs)
            == len(incumbent_games)
            == suite.games_per_opponent,
            "attempted_pairs": len(pairs),
            "completed_pairs": len(gains),
            "mean_gain": sum(gains) / len(gains) if gains else 0.0,
            "candidate_fingerprint": _fingerprint(candidate.params),
            "incumbent_fingerprint": _fingerprint(previous_best.params),
            "pairs": pairs,
        }
        payload["incumbent_scorecard"] = incumbent
    return payload


def _fingerprint(params: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(params, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _comparison_blocks(
    game_key: str, games: list[dict[str, Any]], players: int
) -> dict[str, list[float]]:
    """One unit per independent deal or canonical deterministic opening."""
    blocks: dict[str, dict[int, float]] = {}
    for row in games:
        if not row["score_eligible"]:
            return {}
        moves = tuple(row["opening_moves"])
        if game_key == "four_in_a_row":
            unit = str(min(moves, tuple(6 - col for col in moves)))
        elif game_key == "checkers":
            unit = str(moves)
        else:
            unit = str(row["seed"])
        seats = blocks.setdefault(unit, {})
        seat = row["candidate_seat"]
        if seat in seats:
            return {}
        seats[seat] = row["candidate_reward"] - 0.5
    if any(set(seats) != set(range(players)) for seats in blocks.values()):
        return {}
    return {unit: list(seats.values()) for unit, seats in blocks.items()}


def _heuristic_factory(params: dict[str, Any], label: str) -> AgentFactory:
    def factory(game: Any, _seed: int) -> Any:
        return make_heuristic(game=game, weights=params, label=label)

    return factory


__all__ = ["HeuristicPromotionResult", "promote_heuristic_config_if_better"]
