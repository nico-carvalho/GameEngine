"""Regression coverage from tests/test_packet_review_regressions.py at 11ff0c4."""

from dataclasses import replace

import pytest

from agents.random_agent import RandomAgent
from games.four_in_a_row.game import FourInARowGame
from rl.search_data import SearchDataConfig, generate_search_data


def random_teacher(pid, seed):
    return RandomAgent(seed=seed)


def test_discarded_episodes_cannot_consume_dedupe_keys():
    cfg = SearchDataConfig(seed=4, games=2, max_turns=22)
    game = FourInARowGame()
    all_rows, _ = generate_search_data(game, random_teacher, config=cfg)
    dedup, _ = generate_search_data(game, random_teacher, config=replace(cfg, dedupe=True))
    assert {row.metadata["game_index"] for row in all_rows} == {1}
    assert [row.turn for row in dedup] == [row.turn for row in all_rows]


def test_training_rejects_connect_five_rows_and_failed_terminal_targets():
    from rl.four_in_a_row_data import prepare_search_training_examples
    from rl.provenance import validate_learning_examples

    opts = dict(mirror_augment=False, tactical_oversample=0, tactical_target_override=False)
    rows, _ = generate_search_data(
        FourInARowGame(connect=5), random_teacher, config=SearchDataConfig(seed=19)
    )
    assert rows[0].metadata["board_rules"]["connect"] == 5
    with pytest.raises(ValueError, match="board rules"):
        prepare_search_training_examples(rows, **opts)
    rows, _ = generate_search_data(
        FourInARowGame(), random_teacher, config=SearchDataConfig(seed=19)
    )
    row = rows[0]
    assert validate_learning_examples(rows, "four_in_a_row")
    legacy = {key: value for key, value in row.metadata.items() if key != "board_rules"}
    assert not validate_learning_examples([replace(row, metadata=legacy)], "four_in_a_row")
    with pytest.raises(ValueError, match="terminal value provenance"):
        prepare_search_training_examples(
            [replace(row, metadata={**row.metadata, "terminal_reason": "runner_failure"})], **opts
        )
