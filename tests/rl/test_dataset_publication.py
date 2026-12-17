"""Check regeneration, teacher streams, data identities and legal target boundaries."""

import json
from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

from agents.factory import AgentRequest
from games.registry import make_game
from rl.dataset_split import position_key
from rl.provenance import learning_schema, validate_learning_examples, validate_learning_schema
from rl.registry import get_learner
from rl.search_data import SearchDataConfig, _build_agent, generate_search_data, read_search_data
from rl.target_validation import validate_example


def test_teacher_recipe_gets_deal_and_its_own_stream():
    game = make_game("four_in_a_row")
    request = AgentRequest("alphabeta", "teacher")
    assert _build_agent(request, 1, 123, game=game).depth == game.recommended_alphabeta_depth() == 5
    agent = _build_agent(AgentRequest("random", "teacher"), 1, 123, game=game)
    assert agent._rng.getstate() == Random(123).getstate()
    assert (
        _build_agent(lambda *, seed: AgentRequest("random")(seed), 1, 19, game=game)._rng.getstate()
        == Random(19).getstate()
    )


def test_failed_regeneration_preserves_both_files(tmp_path, monkeypatch):
    path = tmp_path / "existing.jsonl"
    sidecar = Path(f"{path}.generation.json")
    path.write_bytes(b"old")
    sidecar.write_bytes(b"old manifest")
    teacher = AgentRequest("random", "teacher")
    with pytest.raises(ValueError, match="opening_suite"):
        generate_search_data(
            make_game("odin"),
            teacher,
            config=SearchDataConfig(opening_suite="unavailable"),
            output_path=path,
        )
    assert path.read_bytes() == b"old" and sidecar.read_bytes() == b"old manifest"
    original = Path.replace

    def fail_commit(source, target):
        if target == path:
            raise OSError("locked dataset")
        return original(source, target)

    monkeypatch.setattr(Path, "replace", fail_commit)
    with pytest.raises(OSError, match="locked dataset"):
        generate_search_data(
            make_game("four_in_a_row"), teacher, config=SearchDataConfig(seed=19), output_path=path
        )
    assert path.read_bytes() == b"old" and sidecar.read_bytes() == b"old manifest"
    assert set(tmp_path.iterdir()) == {path, sidecar}


def test_variable_dimensions_collect_and_split_but_cannot_train_fixed_cnn(tmp_path):
    key = "four_in_a_row"
    game = make_game(key, rows=7, cols=8, connect=5)
    path = tmp_path / "wide.jsonl"
    generate_search_data(
        game, AgentRequest("random", "teacher"), config=SearchDataConfig(seed=19), output_path=path
    )
    examples = read_search_data(path)
    assert examples and validate_learning_examples(examples, key, game=game)
    assert json.loads(Path(f"{path}.generation.json").read_text())[
        "learning_schema"
    ] == learning_schema(key, game=game)
    ex = examples[1]
    obs = ex.observation
    reflected = [
        v
        for r in range(7)
        for c in reversed(range(8))
        for v in obs[(r * 8 + c) * 3 : (r * 8 + c) * 3 + 3]
    ] + obs[-4:]
    assert position_key(ex) == position_key(replace(ex, observation=reflected))
    with pytest.raises(ValueError, match="board rules"):
        get_learner(key).validate_data(path)


def test_missing_board_is_readable_only_as_legacy():
    key = "four_in_a_row"
    metadata = learning_schema(key)
    del metadata["board_rules"]
    assert validate_learning_schema(metadata, key, allow_legacy=True) is False
    with pytest.raises(ValueError, match="board_rules"):
        validate_learning_schema(metadata, key, allow_legacy=True, game=make_game(key, connect=5))
    with pytest.raises(ValueError, match="board_rules"):
        validate_learning_schema(metadata, key)


@pytest.mark.parametrize("invalid", [-1, 9999, True, 0.0])
def test_invalid_selected_action_rejected(invalid):
    game = make_game("four_in_a_row")
    rows, _ = generate_search_data(game, AgentRequest("random"), config=SearchDataConfig(seed=19))
    with pytest.raises(ValueError, match="selected_action"):
        validate_example(replace(rows[0], selected_action=invalid))


def test_masked_selected_action_rejected():
    rows, _ = generate_search_data(
        make_game("schotten_totten"),
        AgentRequest("random"),
        config=SearchDataConfig(seed=19, require_belief_for_imperfect=False),
    )
    with pytest.raises(ValueError, match="selected_action"):
        validate_example(replace(rows[0], selected_action=rows[0].legal_mask.index(0)))
