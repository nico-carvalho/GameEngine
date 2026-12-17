import json
import random
from dataclasses import asdict, replace

import pytest

from agents.belief_alphabeta_agent import BeliefAlphaBetaAgent
from games.four_in_a_row.game import FourInARowGame
from games.schotten_totten.game import SchottenTottenGame
from rl.dataset_split import position_key, require_disjoint
from rl.final_holdout import final_examples
from rl.search_data import (
    SearchDataConfig,
    SearchDataExample,
    _build_start_positions,
    _targets_from_result,
    read_search_data,
)
from rl.target_validation import validate_example


def example(key):
    game = FourInARowGame() if key == "four" else SchottenTottenGame(seed=3)
    state = game.initial_state()
    mask = game.legal_actions_mask(state)
    n = sum(mask)
    return SearchDataExample(
        game=game.name,
        teacher="test",
        player_id=0,
        turn=0,
        observation=game.observation_tensor(state, 0),
        legal_mask=mask,
        policy_target=[m / n for m in mask],
        value_target=0.0,
        selected_action=None,
    )


@pytest.mark.parametrize("key", ["four", "schotten"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("value_target", float("nan")),
        ("value_target", 2.0),
        ("sample_weight", float("inf")),
        ("sample_weight", -1.0),
    ],
)
def test_ingestion_and_in_memory_training_reject_invalid_targets(tmp_path, key, field, value):
    row = replace(example(key), **{field: value})
    with pytest.raises(ValueError):
        validate_example(row)
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(asdict(row)))
    with pytest.raises(ValueError, match="row 1"):
        read_search_data(path)


@pytest.mark.parametrize("key", ["four", "schotten"])
def test_policy_mask_normalization_and_nonfinite_checks(key):
    row = example(key)
    validate_example(row)
    for policy in [
        [float("nan")] * len(row.legal_mask),
        [-1.0] * len(row.legal_mask),
        [0.0] * len(row.legal_mask),
    ]:
        with pytest.raises(ValueError):
            validate_example(replace(row, policy_target=policy))
    mask = list(row.legal_mask)
    mask[next(i for i, m in enumerate(mask) if m)] = 0
    with pytest.raises(ValueError, match="illegal policy mass"):
        validate_example(replace(row, legal_mask=mask))


def test_equal_actual_cnn_inputs_group_together_across_raw_encodings():
    row = example("four")
    short = replace(row, observation=row.observation[:126])
    other = replace(
        row,
        observation=[0.123 if i % 3 == 0 else x for i, x in enumerate(row.observation[:126])]
        + [1.0, 2.0, 3.0, 4.0],
        legal_mask=[0, 1, 1, 1, 1, 1, 1],
    )
    assert position_key(row) == position_key(short) == position_key(other)
    with pytest.raises(ValueError, match="overlap"):
        require_disjoint([row], [other])
    frozen = final_examples()
    assert len({position_key(x) for x in frozen}) == 32
    with pytest.raises(ValueError, match="overlap"):
        require_disjoint([frozen[0]], frozen)


def test_episode_deals_are_distinct_and_repeatable_with_options_preserved():
    game = SchottenTottenGame(seed=3)
    cfg = SearchDataConfig(games=3, seed=19)
    starts = _build_start_positions(game, cfg, random.Random(19))
    again = _build_start_positions(game, cfg, random.Random(19))
    hands = [tuple(start.build_state().hands[0]) for start in starts]
    assert len(set(hands)) == 3
    assert hands == [tuple(start.build_state().hands[0]) for start in again]


def test_belief_teacher_values_define_policy_and_support_is_separate():
    game = SchottenTottenGame(seed=3)
    state = game.initial_state()
    teacher = BeliefAlphaBetaAgent(depth=1, num_worlds=2, seed=10)
    action = teacher.select_action(game, state)
    result = teacher.last_search_stats().extra["search_result"]
    assert all(
        score.visits == 0 and score.support_count == 2 for score in result.action_scores.values()
    )
    target = _targets_from_result(
        game, state, result, game.legal_actions_mask(state), game.action_to_int(state, action), 0.05
    )
    legal = [p for p, m in zip(target["policy"], game.legal_actions_mask(state), strict=True) if m]
    assert max(legal) > min(legal) and target["metadata"]["target_source"] == "action_values"


def test_holdout_groups_use_float32_and_normalize_signed_zero():
    row = final_examples()[0]
    values = list(row.observation)
    for i, value in enumerate(values[:126]):
        if i % 3:
            values[i] = -0.0 if value == 0 else value + 1e-10
    with pytest.raises(ValueError, match="overlap"):
        require_disjoint([replace(row, observation=values)], [row])


def test_generation_roundtrips_capped_deals_and_random_draw_prefixes(tmp_path):
    from agents.random_agent import RandomAgent
    from games.solitaire.game import SolitaireGame
    from rl.search_data import _state_after_moves, generate_search_data

    class Capped(SolitaireGame):
        max_game_length = 2

    def teacher(pid, seed):
        return RandomAgent(seed=seed)

    config = SearchDataConfig(seed=19, require_belief_for_imperfect=False)
    path = tmp_path / "data.jsonl"
    rows, summary = generate_search_data(Capped(), teacher, config=config, output_path=path)
    assert read_search_data(path) == rows == [] and summary.skipped_examples > 0
    game = SchottenTottenGame()
    config = replace(
        config, random_openings=1, random_opening_min_plies=3, random_opening_max_plies=3
    )
    generate_search_data(game, teacher, config=config, output_path=path)
    episode = json.loads((tmp_path / "data.jsonl.generation.json").read_text())["episodes"][0]
    assert "chance_index" in episode["opening_moves"][2]
    state = _state_after_moves(game, episode["opening_moves"], episode["episode_seed"])
    assert read_search_data(path)[0].observation == game.observation_tensor(
        state, game.current_player(state)
    )


@pytest.mark.parametrize("mirror", [False, True])
def test_external_final_overlap_precedes_any_inference(tmp_path, mirror):
    from rl.final_holdout import final_examples
    from rl.four_in_a_row_eval import evaluate_four_in_a_row_checkpoint

    row = final_examples()[-1]
    if mirror:
        row = replace(
            row,
            observation=[
                row.observation[3 * (7 * r + c) + k]
                for r in range(6)
                for c in reversed(range(7))
                for k in range(3)
            ],
            policy_target=row.policy_target[::-1],
            legal_mask=row.legal_mask[::-1],
            selected_action=None,
        )
    path = tmp_path / "val.jsonl"
    path.write_text(json.dumps(asdict(row)))
    with pytest.raises(ValueError, match="1.*final"):
        evaluate_four_in_a_row_checkpoint(
            checkpoint_dir=str(tmp_path), dataset_path=str(path), tactical_holdout_examples=1
        )


def test_board_mask_gravity_and_terminal():
    from rl.four_in_a_row_data import convert_search_example

    row = example("four")
    bad = replace(row, legal_mask=[0] + [1] * 6, policy_target=[0] + [1 / 6] * 6)
    with pytest.raises(ValueError, match="mask"):
        convert_search_example(bad)
    for indices in ([7], [35, 36, 37, 38]):
        obs = list(row.observation)
        for i in indices:
            obs[3 * i : 3 * i + 3] = [0, 1, 0]
        with pytest.raises(ValueError, match="board"):
            convert_search_example(replace(row, observation=obs))


def test_split_hashes_once_per_row(monkeypatch):
    from rl import dataset_split

    rows = [example("four"), example("schotten"), example("four")]
    calls = []
    original = dataset_split.position_key

    def key(row):
        calls.append(row)
        return original(row)

    monkeypatch.setattr(dataset_split, "position_key", key)
    a, b = dataset_split.split_positions(rows, fraction=0.5)
    assert calls == rows
    assert [rows[0], rows[2]] in (a, b)


def test_non_actor_training_target_rejected_before_tactical_relabel():
    from games.registry import make_game
    from rl.four_in_a_row_data import prepare_search_training_examples
    from rl.provenance import learning_schema, validate_learning_examples

    game = make_game("four_in_a_row")
    state = game.initial_state()
    for col in (0, 4, 0, 4, 0, 4, 2):
        game.apply_action(state, col)
    assert game.current_player(state) == 1
    row = replace(
        example("four"),
        player_id=0,
        observation=game.observation_tensor(state, 0),
        metadata=learning_schema("four_in_a_row"),
    )

    def prepare(x):
        return prepare_search_training_examples(
            [x], mirror_augment=False, tactical_oversample=0, tactical_target_override=True
        )

    with pytest.raises(ValueError, match="actor"):
        validate_learning_examples([row], "four_in_a_row")
    with pytest.raises(ValueError, match="actor"):
        prepare(row)
    actor = replace(row, player_id=1, observation=game.observation_tensor(state, 1))
    assert prepare(actor).examples[0].policy[4] == 1
    legacy = replace(actor, observation=actor.observation[:126])
    assert not validate_learning_examples([legacy], "four_in_a_row")
    assert prepare(legacy).examples[0].policy[4] == 1
