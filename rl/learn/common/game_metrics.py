"""Metric guidance for RL course experiments across registered games."""

from __future__ import annotations

from dataclasses import dataclass, replace

from games.registry import get_game_keys


@dataclass(frozen=True)
class GameMetricProfile:
    """Educational metric profile for one game.

    This module is intentionally descriptive only. Match execution belongs to
    the canonical scoring framework in :mod:`experiments.scoring`.
    """

    game_key: str
    display_name: str
    game_type_summary: str
    primary_metrics: tuple[str, ...]
    secondary_metrics: tuple[str, ...]
    promotion_metrics: tuple[str, ...]
    diagnostic_only_metrics: tuple[str, ...]
    invalid_metrics: tuple[str, ...]
    recommended_score_command: str


_PROFILES: dict[str, GameMetricProfile] = {
    "checkers": GameMetricProfile(
        game_key="checkers",
        display_name="Checkers (International)",
        game_type_summary="deterministic, perfect-information, two-player zero-sum board game",
        primary_metrics=(
            "avg_reward",
            "wins/losses/draws",
            "clean_game_rate",
            "seat-swapped reward",
        ),
        secondary_metrics=("avg_decision_ms", "p95_decision_ms", "search_nodes", "capture depth"),
        promotion_metrics=(
            "strict seeded Scorecard with seat-swapped opponents",
            "promotion_eligible=True in scorecard metadata.integrity",
            "reward and latency gates against stable opponents",
        ),
        diagnostic_only_metrics=(
            "tiny profile smoke runs",
            "random-only opponents",
            "single openings",
        ),
        invalid_metrics=(
            "unrotated seat results",
            "lenient aborted games",
            "heuristic score without match reward",
        ),
        recommended_score_command=(
            "python -m rl.learn.experiments.exp_002_metric_matrix --games checkers "
            "--models heuristic --suite smoke --profile default"
        ),
    ),
    "four_in_a_row": GameMetricProfile(
        game_key="four_in_a_row",
        display_name="4 in a Row",
        game_type_summary="deterministic, perfect-information, two-player zero-sum board game",
        primary_metrics=(
            "avg_reward",
            "wins/losses/draws",
            "clean_game_rate",
            "fixed-opening avg_reward",
            "tactical_accuracy",
            "policy_top1/policy_top3 for supervised checkpoints",
            "value_mae for value-trained checkpoints",
        ),
        secondary_metrics=(
            "unique_states_seen",
            "policy_cross_entropy",
            "policy_kl",
            "avg_decision_ms",
            "p95_decision_ms",
            "reward_per_avg_decision_ms",
            "action-value spread buckets",
        ),
        promotion_metrics=(
            "canonical Scorecard with profile=default or stronger",
            "promotion_eligible=True in scorecard metadata.integrity",
            "dataset provenance sidecar with matching SHA-256 for RL checkpoint scoring",
            "gates from rl.four_in_a_row_score.score_four_in_a_row_checkpoint",
        ),
        diagnostic_only_metrics=(
            "tiny profile scorecards",
            "learning-ladder eval_games results",
            "avg_value_player0 during training",
            "diagnostic RL keys such as rl_tactical_guarded",
        ),
        invalid_metrics=(
            "row-random validation splits for supervised promotion",
            "lenient runs or unseeded stochastic evaluation",
            "self-play reward curves as promotion evidence",
            "forced-action guarded RL promotion without explicit diagnostic flag",
        ),
        recommended_score_command=(
            "python -m cli.score_rl_checkpoint --checkpoint-dir checkpoints "
            "--dataset <validation.jsonl> --profile default"
        ),
    ),
    "schotten_totten": GameMetricProfile(
        game_key="schotten_totten",
        display_name="Schotten Totten",
        game_type_summary="stochastic, imperfect-information, two-player zero-sum card game",
        primary_metrics=(
            "avg_reward",
            "wins/losses/draws",
            "clean_game_rate",
            "belief-safe scorecard reward",
            "determinization sensitivity",
        ),
        secondary_metrics=(
            "avg_decision_ms",
            "p95_decision_ms",
            "search_nodes",
            "belief_worlds",
            "information-set reuse diagnostics",
        ),
        promotion_metrics=(
            "strict seeded Scorecard using belief-aware or information-set-safe agents",
            "promotion_eligible=True in scorecard metadata.integrity",
            "clean_game_rate and reward gates against stable opponents",
        ),
        diagnostic_only_metrics=(
            "non-belief teacher labels",
            "PIMC K=1 sweeps",
            "tiny profile smoke runs",
        ),
        invalid_metrics=(
            "perfect-information teacher labels as promotion data",
            "hidden-state search metrics from an unredacted teacher",
            "single determinization reward as strength evidence",
        ),
        recommended_score_command=(
            "python -m rl.learn.experiments.exp_002_metric_matrix --games schotten_totten "
            "--models heuristic --suite smoke --profile default"
        ),
    ),
    "kingdomino": GameMetricProfile(
        game_key="kingdomino",
        display_name="Kingdomino",
        game_type_summary="stochastic, perfect-information, general-sum score game",
        primary_metrics=(
            "avg_reward",
            "avg_rank",
            "top_reward_rate",
            "score margin when available",
            "clean_game_rate",
        ),
        secondary_metrics=(
            "seat-rotated reward",
            "draft choice quality",
            "territory completion diagnostics",
            "avg_decision_ms",
            "p95_decision_ms",
        ),
        promotion_metrics=(
            "strict seeded Scorecard with candidate rotated through every seat",
            "avg_rank/top_reward_rate plus reward gates",
            "promotion_eligible=True in scorecard metadata.integrity",
        ),
        diagnostic_only_metrics=(
            "tiny profile smoke runs",
            "random-only opponents",
            "unrotated seat evaluations",
        ),
        invalid_metrics=(
            "binary win-rate only for multiplayer score games",
            "raw score without normalization or opponent context",
            "lenient aborted games counted as learning progress",
        ),
        recommended_score_command=(
            "python -m rl.learn.experiments.exp_002_metric_matrix --games kingdomino "
            "--models heuristic --suite smoke --profile default"
        ),
    ),
    "odin": GameMetricProfile(
        game_key="odin",
        display_name="Odin",
        game_type_summary="stochastic, imperfect-information, general-sum multiplayer card game",
        primary_metrics=(
            "avg_reward",
            "avg_rank",
            "top_reward_rate",
            "clean_game_rate",
            "action-family legality and quality diagnostics",
        ),
        secondary_metrics=(
            "seat-rotated reward",
            "hand-size tempo diagnostics",
            "pruned-action recall",
            "avg_decision_ms",
            "p95_decision_ms",
        ),
        promotion_metrics=(
            "strict seeded Scorecard with seat rotation",
            "belief-safe or information-set-safe search opponents",
            "promotion_eligible=True in scorecard metadata.integrity",
        ),
        diagnostic_only_metrics=(
            "tiny profile smoke runs",
            "pruned action filter sweeps",
            "single-seat multiplayer results",
        ),
        invalid_metrics=(
            "two-player win-rate as the only metric for multiplayer settings",
            "hidden-card exact-state teacher labels",
            "lenient runs or unseeded stochastic runs",
        ),
        recommended_score_command=(
            "python -m rl.learn.experiments.exp_002_metric_matrix --games odin "
            "--models heuristic --suite smoke --profile default"
        ),
    ),
    "solitaire": GameMetricProfile(
        game_key="solitaire",
        display_name="Solitaire",
        game_type_summary="stochastic, imperfect-information, single-player card patience",
        primary_metrics=(
            "win_rate",
            "avg_reward",
            "clean_game_rate",
            "foundation_completion",
            "face-down tableau clearance",
            "repetition-loss rate",
            "max-turn-loss rate",
        ),
        secondary_metrics=(
            "avg_decision_ms",
            "p95_decision_ms",
            "stock recycle count",
            "visible-card mobility",
            "determinization sensitivity",
            "hidden-tableau reveal rate",
        ),
        promotion_metrics=(
            "strict seeded Scorecard over fixed replayable deals",
            "belief-safe or determinization-aware search opponents",
            "clean_game_rate and loss-reason breakdown",
            "promotion_eligible=True only after a Solitaire-specific RL gate exists",
        ),
        diagnostic_only_metrics=(
            "tiny profile smoke runs",
            "random or heuristic-only baselines",
            "single-seed deal traces",
            "foundation progress without terminal win rate",
        ),
        invalid_metrics=(
            "unseeded deal batches as promotion evidence",
            "hidden-card exact-state teacher labels",
            "raw move count without repetition/max-turn loss accounting",
            "single determinization reward as strength evidence",
        ),
        recommended_score_command=(
            "python -m rl.learn.experiments.exp_002_metric_matrix --games solitaire "
            "--models heuristic --suite smoke --profile default"
        ),
    ),
}


def metric_profile_for_game(game_key: str) -> GameMetricProfile:
    """Return metric guidance for a registered game key."""

    if game_key == "solitaire_legacy":
        return replace(_PROFILES["solitaire"], game_key=game_key, display_name="Legacy Solitaire")
    if game_key not in _PROFILES:
        available = ", ".join(sorted(_PROFILES))
        raise ValueError(f"unknown metric profile for game {game_key!r}; available: {available}")
    return _PROFILES[game_key]


def list_metric_profiles() -> list[GameMetricProfile]:
    """Return metric profiles in registry order."""

    return [metric_profile_for_game(key) for key in get_game_keys()]


__all__ = [
    "GameMetricProfile",
    "list_metric_profiles",
    "metric_profile_for_game",
]
