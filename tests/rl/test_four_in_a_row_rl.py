"""Tests for the 4-in-a-row RL trainer and checkpoint loader."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest

pytest.importorskip("torch")

from agents.rl_agent import RLAgent, TacticalGuardedRLAgent
from games.four_in_a_row.game import FourInARowGame
from rl.four_in_a_row_cnn import (
    FourInARowSearchTrainingConfig,
    FourInARowTrainingConfig,
    _split_raw_search_examples,
    latest_checkpoint_path,
    load_four_in_a_row_policy_fn,
    train_four_in_a_row,
    train_four_in_a_row_from_search_data,
)
from rl.four_in_a_row_data import (
    generate_tactical_search_examples,
    mirror_training_example,
    prepare_search_training_examples,
)
from rl.four_in_a_row_eval import evaluate_four_in_a_row_checkpoint
from rl.search_data import SearchDataExample


def _checkpoint_dir() -> Path:
    return Path("artifacts") / "pytest_rl" / uuid.uuid4().hex


@pytest.mark.torch
def test_four_in_a_row_cnn_trainer_writes_real_checkpoint():
    checkpoint_dir = _checkpoint_dir()
    try:
        history = train_four_in_a_row(
            FourInARowTrainingConfig(
                iterations=1,
                games_per_iteration=2,
                bootstrap_iterations=1,
                train_steps=1,
                batch_size=4,
                eval_games=0,
                checkpoint_dir=str(checkpoint_dir),
                seed=7,
            )
        )

        assert len(history) == 1
        assert history[0]["source"] == "heuristic"
        assert history[0]["buffer_size"] > 0
        assert history[0]["loss"] > 0.0
        assert latest_checkpoint_path(checkpoint_dir).exists()
        assert (checkpoint_dir / "four_in_a_row" / "history.json").exists()
        assert (checkpoint_dir / "four_in_a_row" / "games.jsonl").exists()

        history_payload = json.loads(
            (checkpoint_dir / "four_in_a_row" / "history.json").read_text(encoding="utf-8")
        )
        assert history_payload[0]["buffer_size"] == history[0]["buffer_size"]
    finally:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)


@pytest.mark.torch
def test_loaded_four_in_a_row_policy_returns_legal_action():
    checkpoint_dir = _checkpoint_dir()
    try:
        train_four_in_a_row(
            FourInARowTrainingConfig(
                iterations=1,
                games_per_iteration=1,
                bootstrap_iterations=1,
                train_steps=1,
                batch_size=4,
                eval_games=0,
                checkpoint_dir=str(checkpoint_dir),
                seed=11,
            )
        )

        policy_fn = load_four_in_a_row_policy_fn(checkpoint_dir=checkpoint_dir)
        game = FourInARowGame()
        state = game.initial_state()
        action = policy_fn(game.observation_tensor(state, 0), game.legal_actions_mask(state))

        assert action in game.legal_actions(state)
    finally:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)


@pytest.mark.torch
def test_four_in_a_row_trainer_can_resume_from_latest_checkpoint():
    checkpoint_dir = _checkpoint_dir()
    try:
        train_four_in_a_row(
            FourInARowTrainingConfig(
                iterations=1,
                games_per_iteration=1,
                bootstrap_iterations=1,
                train_steps=1,
                batch_size=4,
                eval_games=0,
                checkpoint_dir=str(checkpoint_dir),
                seed=17,
            )
        )
        history = train_four_in_a_row(
            FourInARowTrainingConfig(
                iterations=1,
                games_per_iteration=1,
                bootstrap_iterations=0,
                train_steps=1,
                batch_size=4,
                eval_games=0,
                checkpoint_dir=str(checkpoint_dir),
                resume_from=str(latest_checkpoint_path(checkpoint_dir)),
                seed=18,
            )
        )

        assert [row["iteration"] for row in history] == [1, 2]
        assert history[-1]["source"] == "self_play"
    finally:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)


@pytest.mark.torch
def test_four_in_a_row_search_policy_trainer_writes_checkpoint():
    checkpoint_dir = _checkpoint_dir()
    data_path = checkpoint_dir / "search.jsonl"
    try:
        game = FourInARowGame()
        state = game.initial_state()
        example = {
            "game": "4 in a Row",
            "teacher": "test",
            "player_id": 0,
            "turn": 0,
            "observation": game.observation_tensor(state, 0),
            "legal_mask": game.legal_actions_mask(state),
            "policy_target": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "value_target": 0.0,
            "selected_action": 3,
            "root_value": 0.0,
            "search_nodes": 1,
            "search_simulations": 0,
            "search_elapsed_sec": 0.0,
            "metadata": {},
        }
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        data_path.write_text(json.dumps(example) + "\n", encoding="utf-8")

        history = train_four_in_a_row_from_search_data(
            FourInARowSearchTrainingConfig(
                dataset_path=str(data_path),
                epochs=1,
                batch_size=2,
                checkpoint_dir=str(checkpoint_dir),
                seed=23,
                tactical_oversample=1,
                validation_fraction=0.5,
            )
        )

        assert history[0]["examples"] >= 1.0
        assert "val_policy_top1" not in history[0]  # One unique position cannot be held out.
        assert latest_checkpoint_path(checkpoint_dir).exists()
        assert (checkpoint_dir / "four_in_a_row" / "best.pt").exists()
        policy_fn = load_four_in_a_row_policy_fn(checkpoint_dir=checkpoint_dir)
        assert policy_fn(
            game.observation_tensor(state, 0), game.legal_actions_mask(state)
        ) in game.legal_actions(state)
    finally:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)


@pytest.mark.torch
def test_search_validation_fraction_splits_before_mirror_augmentation():
    import random

    game = FourInARowGame()
    raw_examples = [
        _search_example_from_moves(game, [3]),
        _search_example_from_moves(game, [2, 3]),
        _search_example_from_moves(game, [1, 4, 1]),
        _search_example_from_moves(game, [0, 6, 0, 6]),
    ]

    train_raw, validation_raw = _split_raw_search_examples(
        raw_examples,
        rng=random.Random(5),
        validation_fraction=0.5,
    )
    assert train_raw
    assert validation_raw

    train = prepare_search_training_examples(
        train_raw,
        mirror_augment=True,
        tactical_oversample=0,
        tactical_target_override=False,
    ).examples
    validation = prepare_search_training_examples(
        validation_raw,
        mirror_augment=True,
        tactical_oversample=0,
        tactical_target_override=False,
    ).examples
    validation_set = set(_training_identity(example) for example in validation)

    base_train = prepare_search_training_examples(
        train_raw,
        mirror_augment=False,
        tactical_oversample=0,
        tactical_target_override=False,
    ).examples
    train_set = set(_training_identity(example) for example in train)
    for example in base_train:
        mirrored = mirror_training_example(example)
        assert _training_identity(example) in train_set
        assert _training_identity(mirrored) in train_set
        assert _training_identity(example) not in validation_set
        assert _training_identity(mirrored) not in validation_set


@pytest.mark.torch
def test_tactical_guarded_rl_wrapper_uses_public_tactical_shortcut():
    game = FourInARowGame()
    state = game.initial_state()
    for action in [0, 6, 1, 6, 2, 5]:
        game.apply_action(state, action)

    inner = RLAgent(
        policy_fn=lambda _tensor, _mask: 0,
        use_tensor=True,
        label="bad rl",
    )
    agent = TacticalGuardedRLAgent(inner)

    assert game.forced_action(state, game.current_player(state), game.legal_actions(state)) == 3
    assert agent.select_action(game, state) == 3


@pytest.mark.torch
def test_four_in_a_row_tactical_generator_outputs_valid_examples():
    examples = generate_tactical_search_examples(count=4, seed=31, max_random_plies=12)

    assert len(examples) == 4
    for example in examples:
        assert example.game == "4 in a Row"
        assert len(example.legal_mask) == 7
        assert len(example.policy_target) == 7
        assert abs(sum(example.policy_target) - 1.0) < 1e-9


@pytest.mark.torch
def test_four_in_a_row_rl_eval_reports_policy_metrics():
    checkpoint_dir = _checkpoint_dir()
    data_path = checkpoint_dir / "search.jsonl"
    try:
        game = FourInARowGame()
        state = game.initial_state()
        example = {
            "game": "4 in a Row",
            "teacher": "test",
            "player_id": 0,
            "turn": 0,
            "observation": game.observation_tensor(state, 0),
            "legal_mask": game.legal_actions_mask(state),
            "policy_target": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            "value_target": 0.0,
            "selected_action": 3,
            "root_value": 0.0,
            "search_nodes": 1,
            "search_simulations": 0,
            "search_elapsed_sec": 0.0,
            "metadata": {},
        }
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        data_path.write_text(json.dumps(example) + "\n", encoding="utf-8")
        train_four_in_a_row_from_search_data(
            FourInARowSearchTrainingConfig(
                dataset_path=str(data_path),
                epochs=1,
                batch_size=1,
                checkpoint_dir=str(checkpoint_dir),
                seed=41,
            )
        )

        report = evaluate_four_in_a_row_checkpoint(
            checkpoint_dir=str(checkpoint_dir),
            dataset_path=str(data_path),
        )

        assert report.dataset_examples == 1
        assert report.policy_top1 is not None
        assert report.policy_top3 is not None
    finally:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)


def _search_example_from_moves(
    game: FourInARowGame,
    moves: list[int],
) -> SearchDataExample:
    state = game.initial_state()
    for action in moves:
        game.apply_action(state, action)
    player_id = game.current_player(state)
    legal = game.legal_actions(state)
    target = legal[len(legal) // 2]
    policy = [0.0] * game.num_distinct_actions
    policy[target] = 1.0
    return SearchDataExample(
        game=game.name,
        teacher="test",
        player_id=player_id,
        turn=len(moves),
        observation=game.observation_tensor(state, player_id),
        legal_mask=game.legal_actions_mask(state),
        policy_target=policy,
        value_target=0.0,
        selected_action=target,
        root_value=0.0,
        search_nodes=1,
        search_simulations=0,
        search_elapsed_sec=0.0,
        metadata={},
    )


def _training_identity(example) -> str:
    return json.dumps(
        {
            "planes": example.planes,
            "policy": example.policy,
            "legal_mask": example.legal_mask,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
