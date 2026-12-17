from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.random_agent import RandomAgent
from experiments.match_runner import run_match
from games.four_in_a_row.game import FourInARowGame
from games.odin.game import OdinGame
from games.registry import make_game
from games.schotten_totten.game import SchottenTottenGame
from strategy.adapters.registry import get_strategy_adapter
from strategy.observer import DecisionObserver
from strategy.runner import StrategyRunner
from strategy.types import StrategyExperimentSpec
from tests.support.strategy import _new_store


def test_four_in_a_row_interventions_include_paired_responses(tmp_path: Path):
    spec = StrategyExperimentSpec("four_in_a_row", (2,), ("random",))
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="responses")
    arms = runner._opening_arms(2, 42)
    response_arms = [arm for arm in arms if arm[0].startswith("response:")]
    assert response_arms
    assert all(len(actions) == 2 for _treatment, _group, actions in response_arms)
    assert len({group for _treatment, group, _actions in response_arms}) == 4


def test_observer_does_not_change_match_outcome_or_moves(tmp_path: Path):
    spec = StrategyExperimentSpec("four_in_a_row", (2,), ("random",), games_per_configuration=1)
    game_a = FourInARowGame(seed=5)
    baseline = run_match(
        game_a,
        [RandomAgent(seed=10), RandomAgent(seed=11)],
        chance_seed=5,
    )

    with _new_store(tmp_path / "run.sqlite", spec) as store:
        store.add_match(
            match_id="match",
            run_id="test-run",
            game_key="four_in_a_row",
            player_count=2,
            seed=5,
            block_key="block",
            model_by_seat={0: "random", 1: "random"},
            holdout=False,
        )
        observer = DecisionObserver(
            match_id="match",
            store=store,
            adapter=get_strategy_adapter("four_in_a_row"),
            model_by_seat={0: "random", 1: "random"},
        )
        observed = run_match(
            FourInARowGame(seed=5),
            [RandomAgent(seed=10), RandomAgent(seed=11)],
            chance_seed=5,
            observer=observer,
        )
        decisions = store.rows("SELECT * FROM decisions")

    assert observed.rewards == baseline.rewards
    assert [move.action for move in observed.moves] == [move.action for move in baseline.moves]
    assert len(decisions) == len(observed.moves)
    assert all(json.loads(row["legal_actions_json"]) for row in decisions)
    assert all(json.loads(row["post_state_features_json"]) for row in decisions)


def test_hidden_information_features_are_actor_safe():
    schotten = SchottenTottenGame(seed=7)
    schotten_state = schotten.initial_state()
    schotten_features = get_strategy_adapter("schotten_totten").state_features(
        schotten, schotten_state, 0
    )
    assert not any("opponent_hand" in key for key in schotten_features)
    assert "own_hand_mean_value" in schotten_features
    schotten_changed = schotten.clone_state(schotten_state)
    schotten_changed.hands[1] = []
    assert (
        get_strategy_adapter("schotten_totten").state_features(schotten, schotten_changed, 0)
        == schotten_features
    )

    odin = OdinGame(num_players=3, seed=7)
    odin_state = odin.initial_state()
    odin_features = get_strategy_adapter("odin").state_features(odin, odin_state, 0)
    assert not any("opponent_hand" in key for key in odin_features)
    assert "own_hand_size" in odin_features
    odin_changed = odin.clone_state(odin_state)
    odin_changed.hands[1] = []
    assert get_strategy_adapter("odin").state_features(odin, odin_changed, 0) == odin_features


@pytest.mark.parametrize(
    ("game_key", "player_count"),
    [
        ("four_in_a_row", 2),
        ("schotten_totten", 2),
        ("kingdomino", 2),
        ("kingdomino", 3),
        ("kingdomino", 4),
        ("odin", 2),
        ("odin", 3),
        ("odin", 4),
        ("odin", 5),
        ("odin", 6),
        ("checkers", 2),
    ],
)
def test_native_variant_adapters_emit_json_safe_features(game_key: str, player_count: int):
    game = make_game(game_key, num_players=player_count, seed=19)
    state = game.initial_state()
    adapter = get_strategy_adapter(game_key)
    actor = game.current_player(state)
    state_features = adapter.state_features(game, state, actor)
    action = game.legal_actions(state)[0]
    action_features = adapter.action_features(game, state, actor, action)
    json.dumps(state_features)
    json.dumps(action_features)


def test_checkers_action_round_trips_through_json():
    game = make_game("checkers", num_players=2, seed=19)
    state = game.initial_state()
    adapter = get_strategy_adapter("checkers")
    action = game.legal_actions(state)[0]
    encoded = json.loads(json.dumps(adapter.safe_action(action)))
    assert encoded == adapter.safe_action(action)
