import sys
from random import Random

import pytest

from agents.random_agent import RandomAgent
from cli import play_game
from cli.tune_heuristic import FitnessSettings, _candidate_outcome_name, _match_candidate_score
from engine.environment import MatchResult
from experiments.match_metrics import MatchMetrics
from experiments.scoring_runner import run_scored_match
from experiments.scoring_types import ScoringCase
from experiments.search_benchmark_runner import (
    MATRIX_PROFILES,
    _run_benchmark_match,
    run_paired_model_cell,
)
from games.registry import make_game


def test_paired_agent_streams():
    q = run_paired_model_cell(
        game_key="four_in_a_row",
        model_a="random",
        model_b="heuristic",
        profile=MATRIX_PROFILES["tiny"],
        seed=42,
        base_games=100,
        max_turns=0,
        pimc_worlds=1,
        opening_suite="standard",
        opening_limit=2,
    )
    draws = [Random(seed).random() for row in q["games"] for seed in row["agent_seeds"].values()]
    assert len(set(draws)) == len(draws) == 800
    assert q["attempted"] == q["completed"] + q["failed_or_capped"]
    assert q["complete_pairs"] == 0


@pytest.mark.parametrize("key", ["solitaire", "solitaire_legacy"])
def test_solo_outcomes(key):
    settings = FitnessSettings(
        key, 1, "random", 4, 0, False, 1, 0.5, 0, 1, 0, False, 1000, solitaire_outcome_scoring=True
    )
    for internal in (True, False):
        r = MatchResult(
            "Solitaire",
            {0: 0.0},
            1000,
            terminated_cleanly=internal,
            abort_reason=None if internal else "max_turns_exceeded",
            terminal_reason="max_turns_exceeded",
            state_metrics={"foundation_count": 26, "face_down_tableau_count": 0},
        )
        assert _candidate_outcome_name(r, 0) == "abort:max_turns_exceeded"
        assert _match_candidate_score(r, 0, settings) == settings.solitaire_max_turn_abort_score
    r.terminated_cleanly = True
    r.abort_reason = None
    r.terminal_reason = "repeated_position"
    assert _match_candidate_score(r, 0, settings) > 0


@pytest.mark.parametrize("seat", [0, 1])
def test_failure_never_creates_winner_or_draw(seat):
    class Broken(RandomAgent):
        def select_action(self, game, state):
            raise RuntimeError("decision")

    def setup():
        agents = [RandomAgent(seed=7), RandomAgent(seed=8)]
        agents[seat] = Broken()
        return dict(
            game=make_game("four_in_a_row", seed=5),
            agents=agents,
            chance_seed=5,
            max_turns=60,
            pimc_worlds=1,
            initial_state=None,
        )

    s = run_scored_match(**setup(), candidate_seat=0, case=ScoringCase(index=0, key="test"))
    b = _run_benchmark_match(**setup(), strict=True, strict_reproducible=True)
    assert not s.score_eligible and s.winner is b.winner is None
    assert s.rewards == b.rewards == {0: 0, 1: 0}
    assert s.failed_seat == b.failed_seat == seat
    m = MatchMetrics("candidate")
    m.record_match_result(b, 0)
    assert (m.wins, m.draws, m.losses) == (0, 0, 1)


@pytest.mark.parametrize("key", ["solitaire", "solitaire_legacy"])
def test_cli_identifies_variant_and_reason(monkeypatch, capsys, key):
    monkeypatch.setattr(sys, "argv", ["play", "--game", key, "--players", "random", "--seed", "1"])
    play_game.main()
    output = capsys.readouterr().out
    assert (
        f"Game key: {key}\n" in output
        and "Terminal reason:" in output
        and "Master seed: 1" in output
    )


def test_pair_aggregation_requires_both_rotations():
    q = run_paired_model_cell(
        game_key="four_in_a_row",
        model_a="random",
        model_b="heuristic",
        profile=MATRIX_PROFILES["tiny"],
        seed=42,
        base_games=4,
        max_turns=48,
        pimc_worlds=1,
        opening_suite="standard",
        opening_limit=2,
    )
    assert q["complete_pairs"] == 8
    for case in {r["case_id"] for r in q["games"]}:
        assert sorted(r["seat_a"] for r in q["games"] if r["case_id"] == case) == [0, 1]


def test_checkers_batch_ids_are_local_to_each_position():
    from games.checkers.state import P0_KING, P1_MAN, CheckersState

    g = make_game("checkers")
    board = [[0] * 10 for _ in range(10)]
    board[3][0] = P0_KING
    for row, col in [(6, 5), (2, 7), (5, 0), (8, 3), (0, 3), (5, 8), (6, 3)]:
        board[row][col] = P1_MAN
    for s in (g.initial_state(), CheckersState(board=board)):

        def check(state):
            encode = g.action_encoder(state)
            actions = g.legal_actions(state)
            codes = [encode(a) for a in actions]
            assert codes == [g.action_to_int(state, a) for a in actions]
            assert [g.int_to_action(state, c) for c in codes] == actions
            assert sorted(codes) == [i for i, v in enumerate(g.legal_actions_mask(state)) if v]
            return codes

        original = check(s)
        a = g.legal_actions(s)[0]
        undo = g.apply_action(s, a)
        check(s)
        g.undo_action(s, undo)
        assert check(s) == original


def test_initialization_failure_counts_as_failed_attempt(monkeypatch):
    def fail():
        raise RuntimeError("game setup failed")

    game = make_game("four_in_a_row")
    monkeypatch.setattr(game, "initial_state", fail)
    args = dict(
        game=game,
        agents=[RandomAgent(), RandomAgent()],
        chance_seed=2,
        max_turns=44,
        pimc_worlds=1,
        initial_state=None,
    )
    score = run_scored_match(**args, candidate_seat=0, case=ScoringCase(index=0, key="test"))
    bench = _run_benchmark_match(**args, strict=True, strict_reproducible=True)
    for result in (bench, score):
        assert result.rewards == {0: 0, 1: 0} and result.winner is None
        assert result.failed_seat is None and not result.score_eligible
        assert result.abort_reason == "RuntimeError"
