import json
from dataclasses import asdict

import pytest

from games.four_in_a_row.game import FourInARowGame
from rl.provenance import learning_schema
from rl.search_data import SearchDataExample


@pytest.mark.parametrize("rank,hit", [(1, True), (3, True), (4, False), (7, False)])
def test_target_rank_with_stable_legal_top3(rank, hit):
    from rl.four_in_a_row_eval import _topk

    assert ((rank - 1) in _topk([7, 6, 5, 4, 3, 2, 1], 3, [1] * 7)) is hit
    assert _topk([100, 0, 0, 0], 3, [0, 0, 1, 1]) == {2, 3}
    assert _topk([1, 1, 1, 1], 3) == {0, 1, 2}


def test_top3_measures_teacher_target_in_predicted_ranking(monkeypatch, tmp_path):
    from rl import four_in_a_row_cnn as cnn
    from rl.games.four_in_a_row import evaluation as module

    game = FourInARowGame()
    state = game.initial_state()
    # Prediction ranks the teacher's best action third, while the predicted
    # top action is outside the teacher's top three. These definitions disagree.
    row = SearchDataExample(
        game.name,
        "test",
        0,
        0,
        game.observation_tensor(state, 0),
        [1] * 7,
        [0.0, 0.0, 0.1, 0.2, 0.7, 0.0, 0.0],
        0.0,
        4,
    )
    path = tmp_path / "eval.jsonl"
    path.write_text(json.dumps(asdict(row)))
    probs = [0.4, 0.3, 0.0, 0.0, 0.2, 0.06, 0.04]
    monkeypatch.setattr(module, "load_four_in_a_row_policy_fn", lambda **kw: lambda obs, mask: 0)
    monkeypatch.setattr(
        module, "load_four_in_a_row_policy_value_fn", lambda **kw: lambda obs, mask: (probs, 0.0)
    )
    monkeypatch.setattr(
        module,
        "load_four_in_a_row_state_policy_fn",
        lambda **kw: lambda game, state: game.legal_actions(state)[0],
    )
    monkeypatch.setattr(
        module, "load_snapshot", lambda path: cnn.InferenceSnapshot({}, None, "test")
    )
    report = module.evaluate_four_in_a_row_checkpoint(
        checkpoint_dir=str(tmp_path), dataset_path=str(path), tactical_holdout_examples=0
    )
    assert report.value_mae is None and report.value_examples == 0
    assert report.policy_top1 == 0 and report.policy_top3 == 1
    assert report.tag_metrics["untagged"]["policy_top3"] == 1
    assert report.metrics_version == 3 and not report.independent_final_holdout


@pytest.mark.torch
@pytest.mark.parametrize("bad", ["rules", "shape", "format", "tensor"])
def test_all_checkpoint_consumers_refuse_incompatible_identity(tmp_path, bad):
    torch = pytest.importorskip("torch")
    from rl.four_in_a_row_cnn import (
        load_four_in_a_row_policy_fn,
        load_four_in_a_row_policy_value_fn,
        load_four_in_a_row_state_policy_fn,
    )
    from rl.four_in_a_row_models import build_four_in_a_row_model
    from rl.learn.alphazero.mcts import load_four_in_a_row_value_fn

    payload = {
        "learning_schema": learning_schema("four_in_a_row"),
        "rows": 6,
        "cols": 7,
        "connect": 4,
    }
    if bad == "rules":
        payload["learning_schema"]["rules_version"] = 999
    elif bad == "shape":
        payload["cols"] = 8
    elif bad == "tensor":
        state = build_four_in_a_row_model("tiny", rows=6, cols=7).state_dict()
        key = next(key for key, value in state.items() if value.ndim > 1)
        shape = list(state[key].shape)
        shape[0] += 1
        state[key] = torch.zeros(shape)
        payload["model_state"] = state
    else:
        payload = "not a checkpoint"
    path = tmp_path / "bad.pt"
    torch.save(payload, path)
    for load in [
        load_four_in_a_row_policy_fn,
        load_four_in_a_row_policy_value_fn,
        load_four_in_a_row_state_policy_fn,
        load_four_in_a_row_value_fn,
    ]:
        with pytest.raises(
            (ValueError, RuntimeError) if bad == "tensor" else ValueError,
            match="size mismatch" if bad == "tensor" else None,
        ):
            load(checkpoint_path=path)


@pytest.mark.torch
def test_torch_self_play_model_initialization_repeats_before_any_training(tmp_path):
    torch = pytest.importorskip("torch")
    from rl.four_in_a_row_cnn import FourInARowTrainingConfig, train_four_in_a_row

    snapshots = []
    for name, seed in [("a", 19), ("b", 19), ("c", 20)]:
        directory = tmp_path / name
        train_four_in_a_row(
            FourInARowTrainingConfig(iterations=0, seed=seed, checkpoint_dir=str(directory))
        )
        snapshots.append(
            torch.load(directory / "four_in_a_row/latest.pt", map_location="cpu")["model_state"]
        )
    assert snapshots[0].keys() == snapshots[1].keys()
    assert all(torch.equal(value, snapshots[1][key]) for key, value in snapshots[0].items())
    assert any(not torch.equal(value, snapshots[2][key]) for key, value in snapshots[0].items())


@pytest.mark.torch
def test_external_legacy_validation_keeps_lineage_and_values_unverified(tmp_path):
    torch = pytest.importorskip("torch")
    from dataclasses import replace

    from rl.four_in_a_row_cnn import (
        FourInARowSearchTrainingConfig,
        train_four_in_a_row_from_search_data,
    )
    from rl.four_in_a_row_data import generate_tactical_search_examples
    from rl.four_in_a_row_eval import evaluate_four_in_a_row_checkpoint

    train, val = generate_tactical_search_examples(count=2, seed=0)
    (tmp_path / "train").write_text(json.dumps(asdict(train)))
    (tmp_path / "val").write_text(json.dumps(asdict(replace(val, metadata={}))))
    history = train_four_in_a_row_from_search_data(
        FourInARowSearchTrainingConfig(
            str(tmp_path / "train"),
            epochs=1,
            validation_dataset_path=str(tmp_path / "val"),
            checkpoint_dir=str(tmp_path),
            seed=19,
        )
    )
    assert history[0]["val_value_examples"] == 0 and "val_value_mae" not in history[0]
    payload = torch.load(tmp_path / "four_in_a_row/latest.pt", map_location="cpu")
    assert payload["training_lineage_verified"] and not payload["validation_lineage_verified"]
    assert not payload["actor_inputs_verified"]
    assert not evaluate_four_in_a_row_checkpoint(
        checkpoint_dir=str(tmp_path)
    ).independent_final_holdout


@pytest.mark.torch
def test_checkpoint_requires_both_group_manifests_and_matching_live_rules(tmp_path):
    import hashlib

    torch = pytest.importorskip("torch")
    from rl.final_holdout import final_digest
    from rl.four_in_a_row_eval import evaluate_four_in_a_row_checkpoint
    from rl.four_in_a_row_models import build_four_in_a_row_model
    from rl.learn.alphazero.mcts import load_four_in_a_row_value_fn

    path = tmp_path / "model.pt"
    payload = dict(
        model_state=build_four_in_a_row_model("tiny", rows=6, cols=7).state_dict(),
        learning_schema=learning_schema("four_in_a_row"),
        rows=6,
        cols=7,
        connect=4,
        partition_schema="model_inputs.v4",
        training_lineage_verified=True,
        validation_lineage_verified=True,
        value_supervision_verified=True,
        training_group_count=8,
        final_holdout_manifest=final_digest(),
    )

    def independent():
        torch.save(payload, path)
        return evaluate_four_in_a_row_checkpoint(
            checkpoint_dir=str(path), tactical_holdout_examples=1
        ).independent_final_holdout

    assert not independent()
    for part, keys in [("training", ["a" * 64]), ("validation", [])]:
        payload[f"{part}_position_keys"] = keys
        payload[f"{part}_group_count"] = len(keys)
        payload[f"{part}_group_manifest"] = hashlib.sha256(json.dumps(keys).encode()).hexdigest()
    assert independent()
    payload["training_group_count"] = 8
    assert not independent()
    payload["training_group_count"] = 1
    payload["validation_group_manifest"] = "0" * 64
    assert not independent()
    from rl.dataset_split import position_key
    from rl.final_holdout import final_examples

    payload["training_position_keys"] = [position_key(final_examples()[0])]
    with pytest.raises(ValueError, match="overlaps"):
        independent()
    from rl.four_in_a_row_cnn import load_four_in_a_row_state_policy_fn

    policy = load_four_in_a_row_state_policy_fn(path)
    value = load_four_in_a_row_value_fn(path)
    game = FourInARowGame(connect=5)
    with pytest.raises(ValueError, match="connect length"):
        policy(game, game.initial_state())
    with pytest.raises(ValueError, match="connect length"):
        value(game, game.initial_state(), 0)
    game = FourInARowGame()
    assert -1 <= value(game, game.initial_state(), 0) <= 1
    assert policy(game, game.initial_state()) in game.legal_actions(game.initial_state())
