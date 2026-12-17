from __future__ import annotations

import pytest

from agents.defaults import INTERACTIVE, create_agent
from engine.action_policy import ActionPolicyMode
from engine.environment import MatchResult
from games.solitaire.game import (
    SolitaireGame,
)


def test_solitaire_ga_candidate_matches_ui_heuristic_action_policy():
    from cli.tune_heuristic import _make_weighted_agent
    from games.solitaire.evaluation import DEFAULT_WEIGHTS

    game = SolitaireGame(seed=8)
    ui_heuristic = create_agent("heuristic", game=game, profile=INTERACTIVE)
    ga_candidate = _make_weighted_agent(game, DEFAULT_WEIGHTS)

    assert ui_heuristic.action_policy_mode == ActionPolicyMode.GUARDED
    assert ga_candidate.action_policy_mode == ui_heuristic.action_policy_mode


def test_solitaire_ga_scores_max_turn_abort_below_clean_loss():
    from dataclasses import replace

    from cli.tune_heuristic import FitnessSettings, _match_candidate_score

    settings = FitnessSettings(
        game_name="solitaire",
        num_players=1,
        opponent_name="random",
        games_per_eval=1,
        seed_base=0,
        seat_swap=False,
        pimc_worlds=1,
        draw_score=0.5,
        score_margin_weight=0.0,
        score_margin_scale=10.0,
        win_speed_weight=5.0,
        strict_matches=False,
        max_turns=300,
        solitaire_outcome_scoring=True,
    )
    abort = MatchResult(
        game_name="Solitaire",
        rewards={0: 0.0},
        num_turns=300,
        terminated_cleanly=False,
        abort_reason="max_turns_exceeded",
        state_metrics={
            "foundation_count": 20,
            "face_down_tableau_count": 4,
        },
    )
    clean_loss = MatchResult(
        game_name="Solitaire",
        rewards={0: 0.0},
        num_turns=120,
        terminated_cleanly=True,
        terminal_reason="repeated_position",
        state_metrics={
            "foundation_count": 8,
            "face_down_tableau_count": 6,
        },
    )
    win = MatchResult(
        game_name="Solitaire",
        rewards={0: 1.0},
        num_turns=100,
        terminated_cleanly=True,
        terminal_reason="win",
        state_metrics={"foundation_count": 52, "face_down_tableau_count": 0},
    )

    abort_score = _match_candidate_score(abort, 0, settings)
    loss_score = _match_candidate_score(clean_loss, 0, settings)
    win_score = _match_candidate_score(win, 0, settings)

    assert abort_score < 0.0
    assert 0.0 < loss_score < win_score
    assert win_score == pytest.approx(1.05)
    assert _match_candidate_score(win, 0, replace(settings, win_speed_weight=0)) == 1.0


def test_solitaire_ga_seed_rotation_keeps_generation_batches_deterministic():
    from cli.tune_heuristic import FitnessSettings, _candidate_seed

    settings = FitnessSettings(
        game_name="solitaire",
        num_players=1,
        opponent_name="random",
        games_per_eval=20,
        seed_base=8,
        seat_swap=False,
        pimc_worlds=1,
        draw_score=0.5,
        score_margin_weight=0.0,
        score_margin_scale=10.0,
        win_speed_weight=5.0,
        strict_matches=False,
        max_turns=300,
        generation_index=2,
        seed_batch_stride=20,
    )

    assert [_candidate_seed(settings, i) for i in range(3)] == [80040, 80041, 80042]
