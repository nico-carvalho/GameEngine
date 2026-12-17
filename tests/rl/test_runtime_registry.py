"""Exercise runtime capabilities without registering new production games."""

import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from agents.factory import create_agent
from games.four_in_a_row.game import FourInARowGame
from games.registry import GameSpec, _registry, make_game, spec_for_game
from rl.contracts import LearningSpec, TrainingRun
from rl.provenance import learning_schema, validate_learning_schema
from rl.registry import LEARNERS, learning_games
from rl.search_data import SearchDataExample, generate_search_data, read_search_data
from tests.support.one_decision import OneDecision


class TinyGame(OneDecision):
    name = "Tiny"
    num_distinct_actions = 2

    def observation_tensor(self, state, player_id):
        return [1.0]

    def action_to_int(self, state, action):
        return action

    def initial_state_for_seed(self, seed):
        return self.initial_state()


@pytest.mark.parametrize("model", ["alphabeta", "mcts", "heuristic"])
def test_standalone_game_supports_generic_agents(model):
    game = TinyGame()
    agent = create_agent(model, game=game, seed=19)
    assert agent.select_action(game, game.initial_state()) in (0, 1)


def test_callable_factory_cannot_bypass_collection_capability(monkeypatch):
    key = "tiny_test"
    spec = GameSpec(key, "Tiny", lambda seed=0: TinyGame(seed), 1, 1, 1, False)
    monkeypatch.setitem(_registry(), key, spec)
    monkeypatch.setitem(LEARNERS, key, LearningSpec(key, collection=False))
    game = make_game(key, seed=19)
    assert spec_for_game(game) is spec
    assert learning_schema(key, game=game)["game"] == key
    with pytest.raises(ValueError, match="Collection is disabled"):
        generate_search_data(game, lambda: create_agent("random"))


def test_registered_subclass_never_inherits_parent_identity(monkeypatch):
    class CustomBoard(FourInARowGame):
        pass

    key = "custom_board"
    spec = GameSpec(key, "Custom", CustomBoard, 2, 2, 2, False)
    monkeypatch.setitem(_registry(), key, spec)
    for game in (make_game(key), CustomBoard()):
        assert spec_for_game(game) is spec
        assert learning_schema(key, game=game)["game"] == key


def test_add_collection_then_train_without_cli_changes(tmp_path, monkeypatch):
    from cli import generate_search_data, train_search_policy

    key = "tiny_test"
    monkeypatch.setitem(_registry(), key, GameSpec(key, TinyGame.name, TinyGame, 1, 1, 1, False))
    spec = LearningSpec(key)
    monkeypatch.setitem(LEARNERS, key, spec)
    assert key in learning_games("collection") and key not in learning_games("supervised")
    data = tmp_path / "tiny.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate",
            "--game",
            key,
            "--teacher",
            "alphabeta",
            "--teacher-depth",
            "1",
            "--seed",
            "19",
            "--out",
            str(data),
        ],
    )
    generate_search_data.main()
    rows = read_search_data(data)
    assert len(rows) == 1 and rows[0].metadata["game"] == key
    manifest = json.loads(Path(f"{data}.generation.json").read_text())
    assert manifest["schema"] == "search-data-generation.v3"
    assert manifest["learning_schema"] == learning_schema(key)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--game", key, "--data", str(data), "--checkpoint-dir", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as exc:
        train_search_policy.main()
    assert exc.value.code == 2

    def fit(request):
        examples = read_search_data(request.data)
        # Least-squares fit for a constant value model.
        value = sum(x.value_target for x in examples) / len(examples)
        path = Path(request.checkpoint_dir) / "tiny.json"
        path.write_text(json.dumps(value))
        return TrainingRun(
            [{"epoch": 1, "loss": sum((x.value_target - value) ** 2 for x in examples)}], path
        )

    monkeypatch.setitem(LEARNERS, key, replace(spec, supervised=fit))
    assert key in learning_games("supervised")
    train_search_policy.main()
    assert json.loads((tmp_path / "tiny.json").read_text()) == rows[0].value_target
    assert key not in learning_games("self_play")


@pytest.mark.parametrize(
    "key,options",
    [
        ("four_in_a_row", {"rows": 7, "cols": 8, "connect": 5}),
        ("kingdomino", {"board_size": 7}),
        ("odin", {"num_players": 4, "point_limit": 8}),
    ],
)
def test_learning_identity_uses_actual_rules(key, options):
    game = make_game(key, **options)
    schema = learning_schema(key, game=game)
    assert validate_learning_schema(schema, key, game=game)
    with pytest.raises(ValueError):
        validate_learning_schema(schema, key)


def test_same_shape_wrong_variant_or_version_rejected():
    key = "solitaire"
    schema = learning_schema(key)
    for field, value in (
        ("rules_variant", "legacy_any_rank"),
        ("identity_version", 3),
        ("num_players", True),
    ):
        with pytest.raises(ValueError, match="schema"):
            validate_learning_schema({**schema, field: value}, key)
    with pytest.raises(ValueError, match="variant"):
        learning_schema(key, game=make_game("solitaire_legacy"))


def example(key, **options):
    g = make_game(key, seed=19, **options)
    state = g.initial_state()
    pid = g.current_player(state)
    mask = g.legal_actions_mask(state)
    return SearchDataExample(
        g.name,
        "fixture",
        pid,
        0,
        g.observation_tensor(state, pid),
        mask,
        [x / sum(mask) for x in mask],
        0.0,
        mask.index(1),
        metadata=learning_schema(key, game=g),
    )


@pytest.mark.parametrize("key", ["solitaire", "odin"])
def test_dedupe_retains_rule_variants_in_same_partition(key):
    from cli.prepare_rl_dataset import _dedupe_examples
    from rl.dataset_split import split_positions

    if key == "odin":
        a, b = example(key, point_limit=1), example(key, point_limit=15)
    else:
        a, b = example(key), example("solitaire_legacy")
    assert a.observation == b.observation
    newer = replace(a, metadata={**a.metadata, "rules_version": 999})
    legacy = replace(a, metadata={})
    duplicate = replace(a, metadata={**a.metadata, "master_seed": 77})
    rows = _dedupe_examples([a, b, duplicate, newer, legacy, legacy])
    assert rows == [a, b, newer, legacy]
    assert split_positions(rows, fraction=0.5) == (rows, [])


@pytest.mark.multiprocess
@pytest.mark.parametrize("key", learning_games("supervised"))
def test_validation_never_imports_torch(tmp_path, key):
    path = tmp_path / "examples.jsonl"
    path.write_text(json.dumps(asdict(example(key))))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class Forbidden:
    def find_spec(self,name,*args):
        if name.split(".")[0]=="torch":
            raise AssertionError("Unexpected Torch import")
sys.meta_path.insert(0,Forbidden())
from cli import train_rl, generate_search_data, train_search_policy, score_rl_checkpoint, evaluate_rl
train_search_policy.main()
""",
            "--game",
            key,
            "--data",
            str(path),
            "--validate-only",
        ],
        check=True,
    )


@pytest.mark.torch
@pytest.mark.parametrize("key", learning_games("supervised"))
def test_one_epoch_saved_policy_is_reproducible_and_legal(tmp_path, key):
    pytest.importorskip("torch")
    from rl.contracts import SupervisedRequest

    row = example(key)
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps(asdict(row)))
    learner = LEARNERS[key]
    run = learner.supervised(SupervisedRequest(str(data), str(tmp_path), epochs=1, seed=19))
    assert len(run.history) == 1 and run.latest.exists()
    predictions = [learner.inference(run.latest)(row.observation, row.legal_mask) for _ in range(2)]
    assert predictions[0] == predictions[1] and row.legal_mask[predictions[0]]
    assert learner.policy_only is learner.inference
    if key == "four_in_a_row":
        from agents.factory import make_rl

        game = make_game(key, seed=19)
        state = game.initial_state()
        before = game.state_key(state)
        selected = learner.policy_value_lookahead(run.latest)(game, state)
        agent = make_rl(game, checkpoint_dir=str(tmp_path))
        assert selected == agent.select_action(game, state)
        assert selected in game.legal_actions(state)
        assert game.state_key(state) == before
    else:
        assert learner.policy_value_lookahead is None


def test_declared_runtime_capabilities():
    assert set(learning_games("collection")) == set(_registry())
    for method in ("supervised", "inference"):
        assert set(learning_games(method)) == {"four_in_a_row", "schotten_totten"}
    for method in ("self_play", "evaluation", "promotion"):
        assert learning_games(method) == ("four_in_a_row",)


def test_validation_rejects_reserved_positions_before_training(tmp_path):
    from rl.final_holdout import final_examples

    data = tmp_path / "reserved.jsonl"
    data.write_text(json.dumps(asdict(final_examples()[0])))
    with pytest.raises(ValueError, match="overlap"):
        LEARNERS["four_in_a_row"].validate_data(data)
