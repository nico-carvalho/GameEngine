from unittest.mock import patch

import pytest

from rl import four_in_a_row_cnn as cnn
from rl.four_in_a_row_eval import evaluate_four_in_a_row_checkpoint


def test_normalized_best_metric():
    assert cnn._selection_score({"val_loss": 0.1}, "val_loss") > cnn._selection_score(
        {"val_loss": 0.3}, "val_loss"
    )
    assert cnn._selection_score({"val_policy_top1": 0.9}, "val_policy_top1") == 0.9
    with pytest.raises(ValueError):
        cnn._selection_score({"loss": 0.5}, "val_los")


@pytest.mark.torch
def test_eval_uses_one_snapshot_and_deployed_selector(tmp_path):
    torch = pytest.importorskip("torch")
    from games.registry import make_game
    from rl.final_holdout import final_examples
    from rl.four_in_a_row_data import convert_search_example, state_from_planes
    from rl.four_in_a_row_models import MODEL_TINY, build_four_in_a_row_model

    model = build_four_in_a_row_model(MODEL_TINY, rows=6, cols=7)
    for param in model.parameters():
        param.data.zero_()
    path = tmp_path / "test.pt"
    torch.save(dict(model_state=model.state_dict()), path)
    selector = cnn.load_four_in_a_row_state_policy_fn(path)
    g = make_game("four_in_a_row")
    rows = final_examples()
    hits = sum(
        selector(g, state_from_planes(convert_search_example(x).planes))
        == x.policy_target.index(max(x.policy_target))
        for x in rows
    )
    with patch("torch.load", wraps=torch.load) as spy:
        report = evaluate_four_in_a_row_checkpoint(checkpoint_dir=str(path))
    assert report.tactical_holdout_accuracy == hits / len(rows)
    assert spy.call_count == 1 and report.checkpoint_sha256
    assert report.raw_holdout_accuracy != report.tactical_holdout_accuracy


def test_only_full_qualification_roster():
    from games.four_in_a_row.openings import STANDARD_OPENINGS
    from rl.four_in_a_row_score import DEFAULT_SCORE_PAIRS, _roster_errors

    games = [
        dict(opening=o.key, opening_moves=list(o.moves), candidate_seat=s, score_eligible=True)
        for o in STANDARD_OPENINGS
        for s in range(2)
    ]
    rows = [dict(opponent=name, games=list(games)) for _, name in DEFAULT_SCORE_PAIRS]
    assert not _roster_errors(rows)
    rows[0]["games"].pop()
    assert _roster_errors(rows)
    rows[0]["games"].append(games[0])
    assert _roster_errors(rows)


def test_selection_overlap_requires_exact_declared_validation_corpus():
    from rl.four_in_a_row_score import _validation_selection_compatible as allowed

    model = dict(validation_position_keys=["a", "b"], validation_dataset_sha256="hash")
    data = dict(dataset_sha256="hash")
    assert allowed(model, data, {"a", "b"})
    assert allowed(model, data, {"c"})
    assert not allowed(model, data, {"a"})
    assert not allowed(model, dict(dataset_sha256="other"), {"a", "b"})


def test_promotion_gates_with_strong_evidence_and_effective_opponents():
    from types import SimpleNamespace

    from games.four_in_a_row.openings import STANDARD_OPENINGS
    from rl.four_in_a_row_score import DEFAULT_SCORE_PAIRS, _promotion_gates

    games = [
        dict(opening=o.key, opening_moves=o.moves, candidate_seat=seat, score_eligible=True)
        for o in STANDARD_OPENINGS
        for seat in (0, 1)
    ]
    opponents = [
        dict(
            opponent=name,
            games=list(games),
            avg_reward=1.0,
            effective_configuration={
                "opponents": [{"heuristic_configuration": {"weights": {"weight": i}}}]
            },
        )
        for i, (_, name) in enumerate(DEFAULT_SCORE_PAIRS)
    ]

    def passed():
        return all(
            g["passed"]
            for g in _promotion_gates(
                evaluation=SimpleNamespace(
                    tactical_accuracy=1.0,
                    tactical_holdout_accuracy=1.0,
                    policy_top1=1.0,
                    policy_top3=1.0,
                ),
                scorecard=dict(
                    opponents=opponents,
                    clean_game_rate=1.0,
                    metadata={"integrity": {"promotion_eligible": True}},
                ),
                require_policy_metrics=True,
                dataset_provenance={"verified": True},
            )
        )

    assert passed()
    opponents[0]["games"] = games[:2]
    assert not passed()
    opponents[0]["games"] = games
    opponents[1]["effective_configuration"] = opponents[0]["effective_configuration"]
    assert not passed()
