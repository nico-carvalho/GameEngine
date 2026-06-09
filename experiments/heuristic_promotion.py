"""Promotion helper for config-backed heuristic weights."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.defaults import make_weighted_heuristic
from engine.config_registry import ConfigEntry, ConfigRegistry
from experiments.scoring import AgentFactory, ScoringSuite, get_scoring_suite, score_agent_factories
from experiments.scoring_agents import keyed_agent_factory
from experiments.search_benchmarking import MATRIX_PROFILES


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
    suite = get_scoring_suite(suite_name)
    try:
        previous_best = registry.load_best(game_key, "heuristic")
    except FileNotFoundError:
        previous_best = None

    if previous_best is None:
        scorecard = _score_candidate_vs_default_opponents(
            game_key=game_key,
            candidate=candidate,
            suite=suite,
            profile_name=profile_name,
            seed=seed,
            max_turns=max_turns,
            pimc_worlds=pimc_worlds,
        )
        promoted = (
            bool(scorecard["passed"])
            and _promotion_eligible(scorecard)
            and float(scorecard["avg_reward"]) > 0.5
        )
        reason = (
            "no previous best_model.json; candidate passed real scoring"
            if promoted
            else "no previous best_model.json; candidate failed real scoring"
        )
    else:
        scorecard = _score_candidate_vs_best(
            game_key=game_key,
            candidate=candidate,
            previous_best=previous_best,
            suite=suite,
            profile_name=profile_name,
            seed=seed,
            max_turns=max_turns,
            pimc_worlds=pimc_worlds,
        )
        promoted = (
            bool(scorecard["passed"])
            and _promotion_eligible(scorecard)
            and float(scorecard["avg_reward"]) > 0.5
        )
        reason = (
            "candidate beat previous best"
            if promoted
            else "candidate did not beat previous best"
        )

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
        opponent_factories={f"best_v{previous_best.version:03d}": best_factory},
        suite=suite,
        profile_name=profile_name,
        seed=seed,
        max_turns=max_turns,
        pimc_worlds=pimc_worlds,
    )
    return scorecard.to_dict()


def _score_candidate_vs_default_opponents(
    *,
    game_key: str,
    candidate: ConfigEntry,
    suite: ScoringSuite,
    profile_name: str,
    seed: int,
    max_turns: int,
    pimc_worlds: int,
) -> dict[str, Any]:
    profile = MATRIX_PROFILES[profile_name]
    candidate_factory = _heuristic_factory(candidate.params, "Candidate Heuristic")
    opponent_keys, excluded_opponents = _first_promotion_opponents(suite)
    opponent_factories = {
        opponent: keyed_agent_factory(
            opponent,
            profile=profile,
            rl_checkpoint_dir="checkpoints",
        )
        for opponent in opponent_keys
    }
    scorecard = score_agent_factories(
        game_key=game_key,
        candidate_label=f"heuristic_v{candidate.version:03d}",
        candidate_factory=candidate_factory,
        opponent_factories=opponent_factories,
        suite=suite,
        profile_name=profile_name,
        seed=seed,
        max_turns=max_turns,
        pimc_worlds=pimc_worlds,
    )
    payload = scorecard.to_dict()
    if excluded_opponents:
        metadata = payload.setdefault("metadata", {})
        metadata["excluded_default_opponents"] = excluded_opponents
        metadata["exclusion_reason"] = (
            "first promotion has no incumbent best_model.json; "
            "heuristic_tuned may resolve to the candidate/latest config"
        )
    return payload


def _first_promotion_opponents(suite: ScoringSuite) -> tuple[tuple[str, ...], list[str]]:
    opponents: list[str] = []
    excluded: list[str] = []
    for opponent in suite.default_opponents:
        if opponent == "heuristic_tuned":
            excluded.append(opponent)
            continue
        if opponent not in opponents:
            opponents.append(opponent)
    if not opponents:
        opponents.append("heuristic")
    return tuple(opponents), excluded


def _heuristic_factory(params: dict[str, Any], label: str) -> AgentFactory:
    def factory(game: Any, _seed: int) -> Any:
        return make_weighted_heuristic(game, params, label=label)

    return factory


def _promotion_eligible(scorecard: dict[str, Any]) -> bool:
    integrity = scorecard.get("metadata", {}).get("integrity", {})
    return bool(integrity.get("promotion_eligible", False))


__all__ = ["HeuristicPromotionResult", "promote_heuristic_config_if_better"]
