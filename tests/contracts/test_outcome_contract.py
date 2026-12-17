import pytest

from agents.random_agent import RandomAgent
from engine.environment import Environment
from engine.errors import IllegalActionError, MaxTurnsExceeded
from experiments.match_metrics import seat_outcome
from experiments.search_benchmark_runner import run_paired_model_cell
from experiments.search_benchmarking import MATRIX_PROFILES
from games.solitaire.game import SolitaireGame


@pytest.mark.parametrize(
    "rewards,outcomes",
    [
        ({0: 0.5, 1: 0.5, 2: 0}, ["draw", "draw", "loss"]),
        ({0: 1, 1: 0, 2: 0}, ["win", "loss", "loss"]),
        ({0: 0, 1: 0}, ["draw", "draw"]),
        ({0: 1}, ["win"]),
        ({0: 0}, ["loss"]),
    ],
)
def test_shared_per_seat_outcomes(rewards, outcomes):
    assert [seat_outcome(rewards, p) for p in rewards] == outcomes


def test_summary_includes_winner_without_agent_labels(capsys):
    from engine.environment import MatchResult
    from visualization.match_viewer import print_match_summary

    print_match_summary([MatchResult("Solitaire", {0: 1.0}, 100)])
    output = " ".join(capsys.readouterr().out.split())
    assert "P0" in output and "1 wins (100.0%)" in output


def test_opponent_forfeit_rewards_all_other_seats():
    from experiments.scoring_runner import rewards_for_framework_error

    error = IllegalActionError(1, "invalid", [])
    for candidate in range(3):
        assert rewards_for_framework_error(error, candidate, 3) == {0: 1, 1: 0, 2: 1}


def test_tuning_does_not_credit_a_loser_for_another_seats_tie():
    from cli import tune_heuristic as tuning
    from engine.environment import MatchResult

    result = MatchResult("Kingdomino", {0: 0.5, 1: 0.5, 2: 0}, 24)
    settings = tuning.FitnessSettings(
        game_name="kingdomino",
        num_players=3,
        opponent_name="random",
        games_per_eval=1,
        seed_base=0,
        seat_swap=True,
        pimc_worlds=1,
        draw_score=0.5,
        score_margin_weight=0,
        score_margin_scale=1,
        win_speed_weight=0,
        strict_matches=True,
        max_turns=100,
    )
    assert tuning._match_candidate_score(result, 0, settings) == 0.5
    assert tuning._match_candidate_score(result, 2, settings) == 0
    assert tuning._candidate_outcome_name(result, 2) == "loss"


@pytest.mark.parametrize("opponent", ["random", "mcts"])
def test_tuning_opponents_use_the_match_seed(monkeypatch, opponent):
    from engine.environment import MatchResult
    from experiments import heuristic_tuning as tuning
    from games.four_in_a_row.evaluation import DEFAULT_WEIGHTS

    states = []

    def capture(game, agents, **kwargs):
        rival = agents[1]
        states.append(getattr(rival, "search", rival)._rng.getstate())
        return MatchResult(game.name, {0: 1.0, 1: 0.0}, 7)

    monkeypatch.setattr(tuning, "run_match", capture)
    settings = tuning.FitnessSettings(
        game_name="four_in_a_row",
        num_players=2,
        opponent_name=opponent,
        games_per_eval=1,
        seed_base=0,
        seat_swap=False,
        pimc_worlds=1,
        draw_score=0.5,
        score_margin_weight=0,
        score_margin_scale=1,
        win_speed_weight=0,
        strict_matches=True,
        max_turns=42,
    )
    for seed in (19, 19, 23):
        tuning._play_candidate_match(DEFAULT_WEIGHTS, settings, seed, 0)
    assert states[0] == states[1] != states[2]


def test_strict_external_cap_retains_partial_decisions_and_reason():
    game = SolitaireGame(seed=19)
    with pytest.raises(MaxTurnsExceeded) as caught:
        Environment(game, [RandomAgent(seed=19)], max_turns=1, chance_seed=19).run()
    result = caught.value.partial_result
    assert result.num_turns == len(result.moves) == 1
    assert result.moves[0].elapsed_sec > 0
    assert not result.terminated_cleanly and result.abort_reason == "max_turns_exceeded"
    assert result.state_metrics["rules_variant"] == "classic_klondike"


def test_solo_marginal_denominator_and_both_capped_timings_are_retained():
    row = run_paired_model_cell(
        game_key="solitaire",
        model_a="heuristic",
        model_b="alphabeta",
        profile=MATRIX_PROFILES["tiny"],
        seed=19,
        max_turns=1,
        pimc_worlds=1,
        base_games=2,
    )
    assert row["a"]["trials"] == row["b"]["trials"] == 2
    assert row["a"]["independent_deal_blocks"] == 2
    assert row["a"]["win_rate_95_ci"][1] == pytest.approx(0.6576, abs=0.001)
    assert "independent solo deals" in row["a"]["interval_method"]
    assert row["a"]["decision_count"] == row["b"]["decision_count"] == 2
    assert row["a"]["avg_decision_ms"] > 0 and row["b"]["avg_decision_ms"] > 0
    assert row["attempted"] == row["failed_or_capped"] == 4
    assert all(not g["score_eligible"] and g["abort_reason"] for g in row["games"])
    assert all(
        g["configuration"]["game_identity"]["rules_variant"] == "classic_klondike"
        and g["configuration"]["game_identity"]["rules_version"] == 2
        for g in row["games"]
    )


@pytest.mark.parametrize("failure", ["illegal", "exception"])
def test_strict_failed_decision_retains_completed_work(failure):
    class FailingAgent(RandomAgent):
        def reset(self):
            self.calls = 0

        def select_action(self, game, state):
            self.calls += 1
            if self.calls == 2:
                if failure == "exception":
                    raise RuntimeError("failed search")
                return ("invalid",)
            return super().select_action(game, state)

    expected = RuntimeError if failure == "exception" else IllegalActionError
    with pytest.raises(expected) as caught:
        Environment(SolitaireGame(seed=19), [FailingAgent(seed=19)], chance_seed=19).run()
    partial = caught.value.partial_result
    assert partial.num_turns == 1
    assert len(partial.moves) == 2
    assert all(move.elapsed_sec > 0 for move in partial.moves)
    assert partial.abort_reason == expected.__name__
    assert not partial.terminated_cleanly
    from experiments.search_benchmark_runner import _result_details

    assert _result_details(partial)["termination_kind"] == (
        "forfeit" if failure == "illegal" else "runner_failure"
    )


def test_missing_latency_cannot_pass_enabled_latency_gate():
    from experiments.scoring_aggregation import scorecard_gates
    from experiments.scoring_types import ScoringSuite

    gates = scorecard_gates(
        clean_game_rate=1,
        avg_reward=1,
        avg_decision_ms=None,
        p95_decision_ms=None,
        suite=ScoringSuite("test", 1, ()),
        max_avg_decision_ms=10,
        max_p95_decision_ms=20,
    )
    assert all(not gate.passed and gate.value is None for gate in gates if "ms" in gate.name)


def test_benchmark_preserves_seat_forfeit_rewards_and_classification():
    from experiments.search_benchmark_runner import _result_details, _run_benchmark_match
    from games.four_in_a_row.game import FourInARowGame

    class ForfeitingAgent(RandomAgent):
        def select_action(self, game, state):
            return None

    result = _run_benchmark_match(
        FourInARowGame(),
        [ForfeitingAgent(seed=1), RandomAgent(seed=2)],
        chance_seed=19,
    )
    assert result.rewards == {0: 0.0, 1: 1.0}
    assert [seat_outcome(result.rewards, pid) for pid in (0, 1)] == ["loss", "win"]
    assert _result_details(result)["termination_kind"] == "forfeit"
    assert not _result_details(result)["score_eligible"]


def test_solo_failure_and_missing_latency_are_reportable(capsys):
    from experiments.search_benchmark_runner import (
        _run_single_player_match,
        run_paired_benchmark_matrix,
    )

    class Broken(RandomAgent):
        handles_imperfect_information = True

        def select_action(self, game, state):
            return None

    result = _run_single_player_match(
        game=SolitaireGame(19), agent=Broken(), chance_seed=19, pimc_worlds=1, max_turns=100
    )
    assert result.abort_reason == "IllegalActionError" and len(result.moves) == 1
    rows = run_paired_benchmark_matrix(
        game_keys=["four_in_a_row"],
        model_pairs=[("random", "heuristic")],
        profile_names=["tiny"],
        seed=3,
        max_turns=0,
        pimc_worlds=1,
        games_per_pair=1,
    )
    assert rows[0]["a"]["avg_decision_ms"] is None
    assert "unavailable" in capsys.readouterr().out


def test_three_seat_forfeit_retains_both_other_seats():
    from experiments.scoring_runner import run_scored_match
    from experiments.scoring_types import ScoringCase
    from games.odin.game import OdinGame

    class Forfeit(RandomAgent):
        handles_imperfect_information = True

        def select_action(self, game, state):
            return None

    game = OdinGame(num_players=3, seed=1)
    row = run_scored_match(
        game=game,
        agents=[Forfeit(), RandomAgent(), RandomAgent()],
        candidate_seat=1,
        case=ScoringCase(index=0, key="test"),
        chance_seed=1,
        max_turns=100,
        pimc_worlds=1,
        initial_state=None,
    )
    assert row.rewards == {0: 0, 1: 1, 2: 1}
    assert row.winner is None


def test_one_move_unpaired_benchmark_counts_cutoff_and_missing_samples(capsys):
    from experiments.search_benchmark_runner import run_benchmark_matrix

    (row,) = run_benchmark_matrix(
        game_keys=["four_in_a_row"],
        model_keys=["random"],
        profile_names=["tiny"],
        seed=19,
        max_turns=1,
        pimc_worlds=1,
        games_per_cell=1,
    )
    assert (row["wins"], row["draws"], row["losses"], row["attempted"]) == (0, 0, 1, 1)
    assert row["game_records"][0]["termination_kind"] == "external_cutoff"
    assert row["decision_count"] == 0
    assert row["avg_decision_ms"] is row["p95_decision_ms"] is None
    assert "avg=unavailable p95=unavailable" in capsys.readouterr().out


@pytest.mark.parametrize("game_key", ["solitaire", "solitaire_legacy"])
def test_cli_reports_seed_one_solo_loss(monkeypatch, capsys, game_key):
    import sys

    from cli.play_game import main

    monkeypatch.setattr(
        sys, "argv", ["play", "--game", game_key, "--players", "random", "--seed", "1"]
    )
    main()
    output = capsys.readouterr().out
    assert "Result: Loss" in output and "reward=0.00" in output
    assert "Draw" not in output and "[top reward]" not in output


def test_solo_summary_counts_losses_separately_from_wins(capsys):
    from engine.environment import MatchResult
    from visualization.match_viewer import print_match_summary

    matches = [
        MatchResult("Solitaire", {0: reward}, 3, agent_labels={0: "Random"})
        for reward in (0.0, 1.0, 0.0)
    ]
    print_match_summary(matches)
    output = " ".join(capsys.readouterr().out.split())
    assert "1 wins" in output and "Losses: 2" in output and "Draws" not in output


def test_aborted_solo_match_is_not_a_played_loss(capsys):
    from engine.environment import MatchResult
    from visualization.cli_renderer import CLIRenderer
    from visualization.match_viewer import print_match_summary

    game = SolitaireGame(seed=1)
    aborted = Environment(
        game, [RandomAgent(seed=1)], max_turns=0, strict=False, log_aborts=False
    ).run()
    CLIRenderer(game).render_result(aborted)
    output = capsys.readouterr().out
    assert "Aborted" in output and "max_turns_exceeded" in output
    assert "Loss" not in output and "[top reward]" not in output

    win = MatchResult(game.name, {0: 1.0}, 100, agent_labels=aborted.agent_labels)
    print_match_summary([aborted, win])
    output = " ".join(capsys.readouterr().out.split())
    assert "Aborted: 1" in output and "Losses" not in output
    assert "1 wins (100.0%)" in output
