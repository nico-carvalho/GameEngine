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


def test_fair_benchmark_matrix_smoke():
    rows = run_benchmark_matrix(
        game_keys=["four_in_a_row"],
        model_keys=[
            "heuristic",
            "heuristic_tuned",
            "mcts",
            "mcts_full",
            "mcts_trunc_8",
            "mcts_trunc_8_fast",
            "mcts_trunc_8_150",
            "mcts_trunc",
            "mcts_trunc_16",
            "mcts_trunc_16_strong",
            "mcts_trunc_24",
            "mcts_trunc_30_long",
            "mcts_trunc_8_tuned",
            "mcts_trunc_30_tuned",
            "is_puct",
            "is_puct_fast",
            "is_puct_tuned_fast",
            "is_puct_strong",
            "is_puct_pg",
            "is_puct_pg_strong",
            "odin_is_puct_pruned_fast",
            "mcts_pw",
        ],
        profile_names=["tiny"],
        seed=5,
        max_turns=80,
        pimc_worlds=1,
        games_per_cell=2,
        verbose=False,
    )

    assert {row["model"] for row in rows} == {
        "heuristic",
        "heuristic_tuned",
        "mcts",
        "mcts_full",
        "mcts_trunc_8",
        "mcts_trunc_8_fast",
        "mcts_trunc_8_150",
        "mcts_trunc",
        "mcts_trunc_16",
        "mcts_trunc_16_strong",
        "mcts_trunc_24",
        "mcts_trunc_30_long",
        "mcts_trunc_8_tuned",
        "mcts_trunc_30_tuned",
        "is_puct",
        "is_puct_fast",
        "is_puct_tuned_fast",
        "is_puct_strong",
        "is_puct_pg",
        "is_puct_pg_strong",
        "odin_is_puct_pruned_fast",
        "mcts_pw",
    }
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
        model_pairs=[("heuristic", "heuristic_tuned")],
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


def test_paired_benchmark_can_use_4ir_opening_suite():
    rows = run_paired_benchmark_matrix(
        game_keys=["four_in_a_row"],
        model_pairs=[("heuristic", "heuristic_tuned")],
        profile_names=["tiny"],
        seed=7,
        max_turns=80,
        pimc_worlds=1,
        games_per_pair=99,
        opening_suite="tactical",
        opening_limit=2,
        shared_pair_seeds=True,
        verbose=False,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["opening_suite"] == "tactical"
    assert row["base_games"] == 2
    assert row["total_games"] == 4
    assert {game["opening"] for game in row["games"]} == {
        "take_horizontal_win",
        "block_horizontal_win",
    }


def test_diagnostic_model_keys_require_explicit_cli_opt_in():
    parser = argparse.ArgumentParser()

    with pytest.raises(SystemExit):
        _validate_model_keys(
            parser,
            ["alphabeta_pimc_diagnostic"],
            include_diagnostics=False,
        )

    _validate_model_keys(
        parser,
        ["alphabeta_pimc_diagnostic", "mcts_pimc_diagnostic"],
        include_diagnostics=True,
    )


def test_diagnostic_pimc_matrix_rows_are_not_promotion_eligible():
    rows = run_benchmark_matrix(
        game_keys=["schotten_totten"],
        model_keys=["alphabeta_pimc_diagnostic"],
        profile_names=["tiny"],
        seed=8,
        max_turns=160,
        pimc_worlds=1,
        games_per_cell=1,
        verbose=False,
    )

    assert len(rows) == 1
    integrity = rows[0]["metadata"]["integrity"]
    assert integrity["diagnostic_models_included"] is True
    assert integrity["diagnostic_models"] == ["alphabeta_pimc_diagnostic"]
    assert integrity["promotion_eligible"] is False


def test_belief_vs_non_belief_diagnostic_paired_matrix_on_hidden_info_game():
    rows = run_paired_benchmark_matrix(
        game_keys=["schotten_totten"],
        model_pairs=[("belief_alphabeta", "alphabeta_pimc_diagnostic")],
        profile_names=["tiny"],
        seed=9,
        max_turns=160,
        pimc_worlds=1,
        games_per_pair=1,
        verbose=False,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["model_a"] == "belief_alphabeta"
    assert row["model_b"] == "alphabeta_pimc_diagnostic"
    assert row["total_games"] == 2
    assert row["metadata"]["integrity"]["promotion_eligible"] is False


def test_experimental_profiles_stay_out_of_routine_profile_set():
    search_keys = search_model_keys(include_deprecated=False)
    diagnostic_keys = diagnostic_model_keys(include_deprecated=False)

    assert "mcts_trunc_8_tuned" not in PROFILE_MODEL_KEYS
    assert "mcts_trunc_30_tuned" not in PROFILE_MODEL_KEYS
    assert "is_puct_tuned_fast" not in PROFILE_MODEL_KEYS
    assert "odin_is_puct_pruned_fast" not in PROFILE_MODEL_KEYS
    assert "solitaire_alphabeta_pruned" not in PROFILE_MODEL_KEYS
    assert "solitaire_mcts_pruned" not in PROFILE_MODEL_KEYS
    assert "rl_tactical_guarded" not in PROFILE_MODEL_KEYS
    assert "rl_forced" not in PROFILE_MODEL_KEYS
    assert "alphabeta_pimc_diagnostic" not in PROFILE_MODEL_KEYS
    assert "mcts_pimc_diagnostic" not in PROFILE_MODEL_KEYS
    assert "rl_tactical_guarded" in search_keys
    assert "alphabeta_pimc_diagnostic" in search_keys
    assert "mcts_pimc_diagnostic" in search_keys
    assert "heuristic_rules" in search_keys
    assert "alphabeta_rules" in search_keys
    assert "mcts_rules" in search_keys
    assert "solitaire_alphabeta_pruned" in search_keys
    assert "solitaire_mcts_pruned" in search_keys
    assert "alphabeta_pimc_diagnostic" in diagnostic_keys
    assert "mcts_pimc_diagnostic" in diagnostic_keys
    assert "rl_forced" not in search_keys
