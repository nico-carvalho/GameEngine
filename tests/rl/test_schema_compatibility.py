"""Regression coverage from tests/test_followup_acceptance.py at 11ff0c4."""

import json
from dataclasses import asdict, replace

import pytest

from rl.provenance import learning_schema, validate_learning_examples
from rl.search_data import SearchDataExample


@pytest.mark.torch
@pytest.mark.parametrize("field", ["rules_version", "observation_version", "action_codec_version"])
def test_same_size_unsupported_schema_is_rejected_before_schotten_training(tmp_path, field):
    pytest.importorskip("torch")
    from rl.schotten_totten_mlp import (
        ACTION_SIZE,
        INPUT_SIZE,
        SchottenTottenMLPConfig,
        train_schotten_totten_from_search_data,
    )

    metadata = dict(learning_schema("schotten_totten"), **{field: 999})
    example = SearchDataExample(
        "schotten_totten",
        "test",
        0,
        0,
        [0.0] * INPUT_SIZE,
        [1] * ACTION_SIZE,
        [1 / ACTION_SIZE] * ACTION_SIZE,
        0.0,
        0,
        metadata=metadata,
    )
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(json.dumps(asdict(example)), encoding="utf-8")
    output = tmp_path / "model"
    with pytest.raises(ValueError, match="schema"):
        train_schotten_totten_from_search_data(
            SchottenTottenMLPConfig(dataset_path=str(dataset), checkpoint_dir=str(output))
        )
    assert not output.exists()


@pytest.mark.torch
def test_unsupported_resume_schema_is_rejected_before_model_or_output(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from rl.games.four_in_a_row import self_play as trainer

    checkpoint = tmp_path / "unsupported.pt"
    torch.save(
        {"learning_schema": dict(learning_schema("four_in_a_row"), rules_version=999)}, checkpoint
    )
    output = tmp_path / "output"

    def unexpected_model(*args, **kwargs):
        pytest.fail("Resume schema must be validated before constructing a model")

    monkeypatch.setattr(trainer, "build_four_in_a_row_model", unexpected_model)
    with pytest.raises(ValueError, match="schema"):
        trainer.train_four_in_a_row(
            trainer.FourInARowTrainingConfig(
                resume_from=str(checkpoint), checkpoint_dir=str(output)
            )
        )
    assert not output.exists()


def test_wrong_game_and_mixed_legacy_identity_are_not_inferred_from_shapes():
    from games.four_in_a_row.game import FourInARowGame

    game = FourInARowGame()
    state = game.initial_state()
    example = SearchDataExample(
        "four_in_a_row",
        "test",
        0,
        0,
        game.observation_tensor(state, 0),
        game.legal_actions_mask(state),
        [1 / 7] * 7,
        0.0,
        0,
        metadata=learning_schema("four_in_a_row"),
    )
    assert validate_learning_examples([example], "four_in_a_row")
    with pytest.raises(ValueError, match="Wrong game"):
        validate_learning_examples([replace(example, game="odin")], "four_in_a_row")
    with pytest.raises(ValueError, match="Mixed legacy"):
        validate_learning_examples([example, replace(example, metadata={})], "four_in_a_row")
    assert not validate_learning_examples([replace(example, metadata={})], "four_in_a_row")
