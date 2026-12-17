"""Tests for search-generated RL data."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

from agents.belief_alphabeta_agent import BeliefAlphaBetaAgent
from agents.tree_search_agent import AlphaBetaAgent
from games.four_in_a_row.game import FourInARowGame
from games.schotten_totten.game import SchottenTottenGame
from rl.search_data import SearchDataConfig, generate_search_data, read_search_data


def _belief_teacher(player_id: int):
    return BeliefAlphaBetaAgent(
        depth=1,
        num_worlds=1,
        seed=10 + player_id,
        label=f"belief(P{player_id})",
    )


@pytest.mark.slow
def test_schotten_totten_search_data_is_public_and_legal():
    game = SchottenTottenGame(seed=3)
    examples, summary = generate_search_data(
        game,
        _belief_teacher,
        config=SearchDataConfig(games=1, seed=4),
    )

    assert summary.examples == len(examples)
    assert examples
    for example in examples:
        assert len(example.observation) == 1082
        assert len(example.legal_mask) == game.num_distinct_actions
        assert len(example.policy_target) == game.num_distinct_actions
        assert sum(example.policy_target) == pytest.approx(1.0)
        assert -1.0 <= example.value_target <= 1.0
        assert example.selected_action is not None
        assert example.legal_mask[example.selected_action] == 1
        for mask, target in zip(example.legal_mask, example.policy_target, strict=False):
            assert target == 0.0 or mask == 1


def test_imperfect_search_data_requires_belief_aware_teacher():
    game = SchottenTottenGame(seed=3)

    def plain_teacher(_player_id: int):
        return AlphaBetaAgent(depth=1)

    with pytest.raises(ValueError, match="belief-aware teacher"):
        generate_search_data(
            game,
            plain_teacher,
            config=SearchDataConfig(games=1, seed=4),
        )


@pytest.mark.slow
def test_non_belief_teacher_escape_hatch_is_marked_in_examples(tmp_path):
    game = SchottenTottenGame(seed=3)

    def plain_teacher(_player_id: int):
        return AlphaBetaAgent(depth=1)

    examples, _summary = generate_search_data(
        game,
        plain_teacher,
        config=SearchDataConfig(
            games=1,
            seed=4,
            require_belief_for_imperfect=False,
        ),
        output_path=tmp_path / "diagnostic.jsonl",
    )

    assert examples
    assert all(ex.metadata["teacher_non_belief_allowed"] is True for ex in examples)
    assert all(
        ex.metadata["teacher_label_integrity"] == "diagnostic_pimc_k1_non_belief_allowed"
        for ex in examples
    )
    assert {ex.metadata["target_source"] for ex in examples} <= {"selected_action", "world_votes"}
    assert any(ex.metadata["target_source"] == "world_votes" for ex in examples)
    repeated, _ = generate_search_data(
        game,
        plain_teacher,
        config=SearchDataConfig(games=1, seed=4, require_belief_for_imperfect=False),
    )
    assert [(ex.observation, ex.selected_action) for ex in repeated] == [
        (ex.observation, ex.selected_action) for ex in examples
    ]
    import hashlib
    import json

    manifest = json.loads((tmp_path / "diagnostic.jsonl.generation.json").read_text())
    assert (
        manifest["dataset_sha256"]
        == hashlib.sha256((tmp_path / "diagnostic.jsonl").read_bytes()).hexdigest()
    )
    streams = manifest["episodes"][0]["seed_streams"]
    assert len(set([streams["chance"], *streams["agents"], *streams["wrappers"]])) == 5
    assert examples[0].metadata["seed_streams"] == streams


@pytest.mark.slow
def test_search_data_jsonl_round_trip():
    game = SchottenTottenGame(seed=5)
    out_dir = Path("artifacts") / "pytest_search_data"
    out_path = out_dir / f"{uuid.uuid4().hex}.jsonl"
    try:
        examples, summary = generate_search_data(
            game,
            _belief_teacher,
            config=SearchDataConfig(games=1, seed=6),
            output_path=out_path,
        )
        loaded = read_search_data(out_path)
        assert summary.output_path == str(out_path)
        assert len(loaded) == len(examples)
        assert loaded[0].policy_target == examples[0].policy_target
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)


def test_four_in_a_row_search_data_uses_openings_and_root_targets():
    game = FourInARowGame(seed=11)

    def teacher(_player_id: int):
        return AlphaBetaAgent(depth=2, label="ab")

    examples, summary = generate_search_data(
        game,
        teacher,
        config=SearchDataConfig(
            games=1,
            opening_suite="tactical",
            opening_limit=1,
            random_openings=2,
            random_opening_min_plies=2,
            random_opening_max_plies=4,
            dedupe=True,
            seed=12,
        ),
    )

    assert summary.examples == len(examples)
    assert examples
    assert any(ex.metadata.get("source") == "opening_suite" for ex in examples)
    assert any(ex.metadata.get("source") == "random_opening" for ex in examples)
    for example in examples:
        assert example.root_value is not None
        assert example.action_values is not None
        assert example.value_target == pytest.approx(example.root_value)
        assert example.sample_weight >= 1.0


@pytest.mark.slow
@pytest.mark.torch
def test_schotten_totten_mlp_trains_from_search_data():
    pytest.importorskip("torch")
    from rl.schotten_totten_mlp import (
        SchottenTottenMLPConfig,
        latest_checkpoint_path,
        load_schotten_totten_policy_fn,
        train_schotten_totten_from_search_data,
    )

    game = SchottenTottenGame(seed=7)
    out_dir = Path("artifacts") / "pytest_st_search_rl" / uuid.uuid4().hex
    data_path = out_dir / "data.jsonl"
    checkpoint_dir = out_dir / "checkpoints"
    try:
        generate_search_data(
            game,
            _belief_teacher,
            config=SearchDataConfig(games=1, seed=8),
            output_path=data_path,
        )
        history = train_schotten_totten_from_search_data(
            SchottenTottenMLPConfig(
                dataset_path=str(data_path),
                epochs=1,
                batch_size=16,
                hidden_size=32,
                checkpoint_dir=str(checkpoint_dir),
                seed=9,
            )
        )
        assert history[0]["loss"] > 0.0
        assert latest_checkpoint_path(checkpoint_dir).exists()

        policy_fn = load_schotten_totten_policy_fn(checkpoint_dir=checkpoint_dir)
        state = game.initial_state()
        action_id = policy_fn(
            game.observation_tensor(state, 0),
            game.legal_actions_mask(state),
        )
        action = game.int_to_action(state, action_id)
        assert action in game.legal_actions(state)
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
