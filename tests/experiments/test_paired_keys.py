"""Regression coverage from tests/test_packet_review_regressions.py at 11ff0c4."""

import pytest

from experiments.search_benchmark_runner import run_paired_model_cell
from experiments.search_benchmarking import MATRIX_PROFILES


def test_identical_paired_benchmark_keys_cannot_double_count_games():
    with pytest.raises(ValueError, match="distinct model keys"):
        run_paired_model_cell(
            game_key="four_in_a_row",
            model_a="random",
            model_b="random",
            profile=MATRIX_PROFILES["tiny"],
            seed=19,
            max_turns=100,
            pimc_worlds=1,
            base_games=1,
        )
