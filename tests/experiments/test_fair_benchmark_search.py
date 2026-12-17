import argparse

import pytest

from cli.fair_benchmark_search import (
    _validate_model_keys,
    run_benchmark_matrix,
    run_fair_benchmark,
    run_paired_benchmark_matrix,
)
from experiments.search_benchmarking import (
    PROFILE_MODEL_KEYS,
    diagnostic_model_keys,
    search_model_keys,
)


def test_fair_mcts_benchmark_smoke():
    metrics = run_fair_benchmark(
        game_key="four_in_a_row",
        matchup="mcts",
        games=1,
        seed=3,
        mcts_iterations=2,
        mcts_time_limit_sec=None,
        alphabeta_depth=1,
        belief_worlds=1,
        pimc_worlds=1,
        max_turns=80,
        verbose=False,
    )

    assert set(metrics) == {"MCTS(n=2)", "IS-PUCT(n=2)"}
    assert all(metric.total_games == 1 for metric in metrics.values())


def test_fair_alphabeta_benchmark_smoke():
    metrics = run_fair_benchmark(
        game_key="four_in_a_row",
        matchup="alphabeta",
        games=1,
        seed=4,
        mcts_iterations=1,
        mcts_time_limit_sec=None,
        alphabeta_depth=1,
        belief_worlds=4,
        pimc_worlds=1,
        max_turns=80,
        verbose=False,
    )

    assert set(metrics) == {"AlphaBeta(d=1)", "BeliefAlphaBeta(d=1,K=4)"}
    assert all(metric.total_games == 1 for metric in metrics.values())


@pytest.mark.slow
def test_fair_benchmark_matrix_smoke():
    rows = run_benchmark_matrix(
        game_keys=["four_in_a_row"],
        model_keys=list(PROFILE_MODEL_KEYS),
        profile_names=["tiny"],
        seed=5,
        max_turns=80,
        pimc_worlds=1,
        games_per_cell=2,
        verbose=False,
    )

    assert {row["model"] for row in rows} == set(PROFILE_MODEL_KEYS)
    assert all(row["profile"] == "tiny" for row in rows)
    assert all(row["games"] == 2 for row in rows)
    assert all(row["metadata"]["integrity"]["promotion_eligible"] is False for row in rows)


def test_single_player_benchmark_matrix_scores_turn_cap_as_loss():
    rows = run_benchmark_matrix(
        game_keys=["solitaire"],
        model_keys=["heuristic"],
        profile_names=["tiny"],
        seed=5,
        max_turns=5,
        pimc_worlds=1,
        games_per_cell=1,
        verbose=False,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["games"] == 1
    assert row["wins"] == 0
    assert row["losses"] == 1
    assert row["draws"] == 0


def test_single_player_paired_benchmark_scores_models_independently():
    rows = run_paired_benchmark_matrix(
        game_keys=["solitaire"],
        model_pairs=[("heuristic", "mcts_trunc_8_fast")],
        profile_names=["tiny"],
        seed=6,
        max_turns=5,
        pimc_worlds=1,
        games_per_pair=1,
        verbose=False,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["total_games"] == 2
    assert row["a"]["wins"] + row["a"]["losses"] + row["a"]["draws"] == 1
    assert row["b"]["wins"] + row["b"]["losses"] + row["b"]["draws"] == 1


@pytest.mark.slow
def test_paired_benchmark_matrix_smoke():
    rows = run_paired_benchmark_matrix(
        game_keys=["four_in_a_row"],
        model_pairs=[("is_puct", "mcts")],
        profile_names=["tiny"],
        seed=6,
        max_turns=80,
        pimc_worlds=1,
        games_per_pair=1,
        verbose=False,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["model_a"] == "is_puct"
    assert row["model_b"] == "mcts"
    assert row["base_games"] == 1
    assert row["total_games"] == 2
    assert row["a"]["wins"] + row["a"]["losses"] + row["a"]["draws"] == 2
    assert row["b"]["wins"] + row["b"]["losses"] + row["b"]["draws"] == 2


@pytest.mark.slow
def test_paired_benchmark_can_use_4ir_opening_suite():
    rows = run_paired_benchmark_matrix(
        game_keys=["four_in_a_row"],
        model_pairs=[("heuristic", "mcts_trunc_8_fast")],
        profile_names=["tiny"],
        seed=7,
        max_turns=80,
        pimc_worlds=1,
        games_per_pair=3,
        opening_suite="tactical",
        opening_limit=2,
        shared_pair_seeds=True,
        verbose=False,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["opening_suite"] == "tactical"
    assert row["base_games"] == 6
    assert row["total_games"] == 12
    assert {game["opening"] for game in row["games"]} == {
        "take_horizontal_win",
        "block_horizontal_win",
    }


def test_removed_diagnostic_model_keys_are_always_rejected():
    parser = argparse.ArgumentParser()

    with pytest.raises(SystemExit):
        _validate_model_keys(
            parser,
            ["alphabeta_pimc_diagnostic"],
            include_diagnostics=False,
        )

    with pytest.raises(SystemExit):
        _validate_model_keys(
            parser,
            ["alphabeta_pimc_diagnostic"],
            include_diagnostics=True,
        )


def test_removed_diagnostic_model_cannot_run_matrix():
    with pytest.raises(ValueError, match="unknown search model key"):
        run_benchmark_matrix(
            game_keys=["schotten_totten"],
            model_keys=["alphabeta_pimc_diagnostic"],
            profile_names=["tiny"],
            seed=8,
            max_turns=160,
            pimc_worlds=1,
            games_per_cell=1,
            verbose=False,
        )


def test_belief_vs_removed_diagnostic_pair_is_rejected():
    with pytest.raises(ValueError, match="unknown search model key"):
        run_paired_benchmark_matrix(
            game_keys=["schotten_totten"],
            model_pairs=[("belief_alphabeta", "alphabeta_pimc_diagnostic")],
            profile_names=["tiny"],
            seed=9,
            max_turns=160,
            pimc_worlds=1,
            games_per_pair=1,
            verbose=False,
        )


def test_model_sets_are_exactly_the_simplified_catalog():
    search_keys = search_model_keys(include_deprecated=False)
    diagnostic_keys = diagnostic_model_keys(include_deprecated=False)

    expected = {
        "random",
        "heuristic",
        "mcts",
        "mcts_trunc_8_fast",
        "alphabeta",
        "belief_alphabeta",
        "is_puct",
        "is_puct_fast",
    }
    assert set(PROFILE_MODEL_KEYS) == expected
    assert set(search_keys) == expected
    assert diagnostic_keys == ()
