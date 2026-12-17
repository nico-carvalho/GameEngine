import json
import random
from dataclasses import asdict

import pytest

from cli.prepare_rl_dataset import _hash_split_examples
from games.four_in_a_row.game import FourInARowGame
from rl.dataset_split import position_key, require_disjoint
from rl.four_in_a_row_cnn import (
    FourInARowSearchTrainingConfig,
    _split_raw_search_examples,
    train_four_in_a_row_from_search_data,
)
from rl.four_in_a_row_data import encode_state_planes, state_from_planes
from rl.provenance import learning_schema
from rl.search_data import SearchDataExample


def example(moves=()):
    game = FourInARowGame()
    state = game.initial_state()
    for action in moves:
        game.apply_action(state, action)
    pid = game.current_player(state)
    return SearchDataExample(
        metadata=learning_schema("four_in_a_row"),
        game=game.name,
        teacher="test",
        player_id=pid,
        turn=len(moves),
        observation=game.observation_tensor(state, pid),
        legal_mask=game.legal_actions_mask(state),
        policy_target=[1 / 7] * 7,
        value_target=0.0,
        selected_action=3,
    )


def test_grouped_split_never_separates_duplicates_or_reflections():
    from cli.prepare_rl_dataset import _dedupe_examples

    left, right, center = example((0,)), example((6,)), example((3,))
    assert position_key(left) == position_key(right)
    assert _dedupe_examples([left, right, center]) == [left, center]
    for seed in range(12):
        data = [left] * 3 + [right] * 4 + [center] * 2
        for train, validation in (
            _hash_split_examples(data, val_fraction=0.1, seed=seed),
            _split_raw_search_examples(data, validation_fraction=0.1, rng=random.Random(seed)),
        ):
            assert train and validation
            assert len(train) + len(validation) == len(data)
            require_disjoint(train, validation)
        assert _hash_split_examples([left, right], val_fraction=0.5, seed=seed)[1] == []


@pytest.mark.torch
@pytest.mark.parametrize("validation_moves", [(0,), (6,)])
def test_explicit_validation_overlap_rejected_before_checkpoint_creation(
    tmp_path, validation_moves
):
    pytest.importorskip("torch")
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "validation.jsonl"
    train_path.write_text(json.dumps(asdict(example((0,)))) + "\n", encoding="utf-8")
    val_path.write_text(json.dumps(asdict(example(validation_moves))) + "\n", encoding="utf-8")
    checkpoint = tmp_path / "model"
    with pytest.raises(ValueError, match="overlap"):
        train_four_in_a_row_from_search_data(
            FourInARowSearchTrainingConfig(
                dataset_path=str(train_path),
                validation_dataset_path=str(val_path),
                checkpoint_dir=str(checkpoint),
                epochs=1,
            )
        )
    assert not checkpoint.exists()


def test_reconstructed_planes_keep_winning_move_and_bitboards_consistent():
    game = FourInARowGame()
    state = game.initial_state()
    for action in (0, 6, 1, 6, 2, 5):
        game.apply_action(state, action)
    rebuilt = state_from_planes(encode_state_planes(state, 0))
    assert game.legal_actions(rebuilt) == game.legal_actions(state)
    for _ in range(2):
        undo = game.apply_action(rebuilt, 3)
        assert game.is_terminal(rebuilt) and game.rewards(rebuilt)[0] == 1
        game.undo_action(rebuilt, undo)
    assert rebuilt.grid == state.grid


@pytest.mark.torch
def test_disjoint_external_validation_trains_and_records_actual_training_positions(tmp_path):
    torch = pytest.importorskip("torch")
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text(json.dumps(asdict(example((0,)))) + "\n", encoding="utf-8")
    validation.write_text(json.dumps(asdict(example((3,)))) + "\n", encoding="utf-8")
    history = train_four_in_a_row_from_search_data(
        FourInARowSearchTrainingConfig(
            dataset_path=str(train),
            validation_dataset_path=str(validation),
            checkpoint_dir=str(tmp_path / "model"),
            epochs=1,
            batch_size=2,
        )
    )
    assert "val_policy_top1" in history[0]
    payload = torch.load(tmp_path / "model" / "four_in_a_row" / "latest.pt", map_location="cpu")
    assert payload["training_lineage_verified"]
    assert payload["actor_inputs_verified"]
    assert payload["training_position_keys"] == [position_key(example((0,)))]
    assert position_key(example((3,))) not in payload["training_position_keys"]


@pytest.mark.parametrize("same_path", [True, False])
def test_same_path_and_partial_overlap_reject_before_model_output(tmp_path, same_path):
    train = tmp_path / "train.jsonl"
    train.write_text(
        "\n".join(json.dumps(asdict(row)) for row in [example((0,)), example((3,))]),
        encoding="utf-8",
    )
    validation = train if same_path else tmp_path / "validation.jsonl"
    if not same_path:
        validation.write_text(
            "\n".join(json.dumps(asdict(row)) for row in [example((3,)), example((1,))]),
            encoding="utf-8",
        )
    output = tmp_path / "checkpoint"
    with pytest.raises(ValueError, match="overlap"):
        train_four_in_a_row_from_search_data(
            FourInARowSearchTrainingConfig(
                dataset_path=str(train),
                validation_dataset_path=str(validation),
                checkpoint_dir=str(output),
                epochs=1,
            )
        )
    assert not output.exists()
