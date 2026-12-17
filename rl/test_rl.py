"""Smoke checks for the 4IR RL learning ladder.

Run before long experiments with:

    python -m rl.test_rl

The checks are intentionally small. They verify imports, legal-action
handling, short training loops, baseline plumbing, and optional DQN support
without touching the production 4IR checkpoint path.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from engine.game import Game
from games.four_in_a_row.game import FourInARowGame
from games.registry import get_game_keys
from rl.learn.alphazero.mcts import mcts_visit_policy
from rl.learn.alphazero.self_play import SelfPlayConfig, generate_self_play
from rl.learn.common.env import FourInARowEnv
from rl.learn.common.game_metrics import list_metric_profiles, metric_profile_for_game
from rl.learn.common.metrics import (
    policy_topk_accuracy,
    score_agent_against_baselines,
    value_mae,
)
from rl.learn.common.registry import list_experiments, list_models
from rl.learn.dqn.dqn import DQNConfig, train_dqn
from rl.learn.dqn.models import torch_available
from rl.learn.experiments.exp_000_game_probe import GameProbeConfig
from rl.learn.experiments.exp_000_game_probe import run as run_game_probe
from rl.learn.experiments.exp_001_random import BaselineExperimentConfig, run_baselines
from rl.learn.experiments.exp_003_dataset_audit import audit_dataset
from rl.learn.experiments.exp_004_score_explainer import explain_score_payload
from rl.learn.experiments.exp_010_tabular_q import (
    TabularQExperimentConfig,
)
from rl.learn.experiments.exp_010_tabular_q import (
    run as run_tabular_q,
)
from rl.learn.experiments.exp_039_mcts import (
    MCTSExperimentConfig,
)
from rl.learn.experiments.exp_039_mcts import (
    run as run_mcts_exp,
)
from rl.learn.imitation.policy_imitation import (
    apply_confidence_weights,
    write_confidence_weighted_dataset,
)
from rl.learn.linear.q_linear import LinearQConfig, train_linear_q
from rl.learn.tabular.q_learning import TabularQAgent, TabularQConfig, train_q_learning
from rl.learn.tabular.sarsa import TabularSarsaConfig, train_expected_sarsa, train_sarsa
from rl.search_data import SearchDataExample


def test_course_docs_exist() -> None:
    root = Path(__file__).resolve().parent
    required = [
        root / "RL_COURSE.md",
        root / "course" / "01_rl_foundations.md",
        root / "course" / "02_reward_hacking.md",
        root / "course" / "03_value_methods.md",
        root / "course" / "04_deep_rl.md",
        root / "course" / "05_search_supervision.md",
        root / "course" / "06_mcts_alphazero.md",
        root / "course" / "07_cross_game_metrics.md",
        root / "course" / "GLOSSARY.md",
        root / "course" / "EXERCISES.md",
    ]
    missing = [str(path) for path in required if not path.exists()]
    assert not missing


def test_learning_ladder_registry() -> None:
    experiment_keys = {spec.key for spec in list_experiments()}
    model_keys = {spec.key for spec in list_models()}
    assert "exp_000_game_probe" in experiment_keys
    assert "exp_010_tabular_q" in experiment_keys
    assert "exp_002_metric_matrix" in experiment_keys
    assert "exp_003_dataset_audit" in experiment_keys
    assert "exp_004_score_explainer" in experiment_keys
    assert "exp_035_confidence_weighted" in experiment_keys
    assert "exp_040_neural_mcts" in experiment_keys
    assert "exp_050_az_selfplay" in experiment_keys
    assert "q_tabular_4x4" in model_keys
    assert "az_selfplay_v1" in model_keys


def test_game_metric_profiles_smoke() -> None:
    profiles = {profile.game_key: profile for profile in list_metric_profiles()}
    assert set(profiles) == set(get_game_keys())
    for game_key in get_game_keys():
        profile = metric_profile_for_game(game_key)
        assert profile.primary_metrics
        assert profile.invalid_metrics
        assert profile.recommended_score_command


def test_game_probe_smoke() -> None:
    for game_key in get_game_keys():
        report = run_game_probe(GameProbeConfig(game_key=game_key, seed=1))
        assert report["game"] == game_key
        assert report["metric_profile"]["game_key"] == game_key
        assert "legal_actions_mask" in report
        assert "observation_tensor" in report


def test_env_step_and_state_key() -> None:
    env = FourInARowEnv(rows=4, cols=4, connect=4, seed=1)
    key = env.state_key()
    result = env.step(env.legal_actions()[0])
    assert key != env.state_key()
    assert result.actor == 0
    assert not result.done
    assert result.next_legal_actions


def test_tabular_q_smoke() -> None:
    summary = train_q_learning(TabularQConfig(episodes=8, epsilon_decay_steps=8, seed=2))
    assert summary.unique_states > 0
    game = FourInARowGame(rows=4, cols=4, connect=4)
    state = game.initial_state()
    agent = TabularQAgent(summary.q_table)
    assert agent.select_action(game, state) in game.legal_actions(state)


def test_model_scoring_smoke() -> None:
    summary = train_q_learning(TabularQConfig(episodes=4, epsilon_decay_steps=4, seed=22))
    scores = score_agent_against_baselines(
        lambda: TabularQAgent(summary.q_table),
        rows=4,
        cols=4,
        connect=4,
        baseline_keys=("random",),
        games_per_pair=1,
        seed=23,
    )
    assert set(scores) == {"random"}
    assert 0.0 <= scores["random"]["avg_reward"] <= 1.0
    assert scores["random"]["metadata"]["integrity"]["promotion_eligible"] is False
    assert scores["random"]["metadata"]["integrity"]["strict"] is True

    report = run_tabular_q(
        TabularQExperimentConfig(
            training=TabularQConfig(episodes=4, epsilon_decay_steps=4, seed=24),
            eval_games=1,
            score_baselines=("random",),
        )
    )
    assert "scores" in report
    assert "random" in report["scores"]
    assert report["metadata"]["integrity"]["promotion_eligible"] is False


def test_sarsa_smoke() -> None:
    cfg = TabularSarsaConfig(episodes=6, epsilon_decay_steps=6, seed=3)
    sarsa = train_sarsa(cfg)
    expected = train_expected_sarsa(cfg)
    assert sarsa.unique_states > 0
    assert expected.unique_states > 0


def test_linear_q_smoke() -> None:
    summary = train_linear_q(
        LinearQConfig(rows=4, cols=4, connect=4, episodes=6, epsilon_decay_steps=6, seed=4)
    )
    assert len(summary.weights) > 0
    assert any(abs(value) > 0.0 for value in summary.weights.values())


def test_mcts_self_play_smoke() -> None:
    game = FourInARowGame(rows=4, cols=4, connect=4)
    state = game.initial_state()
    policy = mcts_visit_policy(game, state, iterations=4, seed=5)
    assert len(policy) == game.num_distinct_actions
    assert abs(sum(policy) - 1.0) < 1e-9

    leaf_disc_counts: list[int] = []

    def value_fn(_game: Game, leaf_state: Any, _player_id: int) -> float:
        leaf_disc_counts.append(sum(1 for row in leaf_state.grid for cell in row if cell != 0))
        return 0.0

    mcts_visit_policy(game, state, iterations=1, value_fn=value_fn, seed=15)
    assert leaf_disc_counts
    assert set(leaf_disc_counts) == {1}

    examples = generate_self_play(
        SelfPlayConfig(games=1, rows=4, cols=4, connect=4, mcts_iterations=4, seed=6)
    )
    assert examples
    assert len(examples[0].visit_policy) == 4

    report = run_mcts_exp(
        MCTSExperimentConfig(
            self_play=SelfPlayConfig(
                games=1,
                rows=4,
                cols=4,
                connect=4,
                mcts_iterations=2,
                seed=16,
            ),
            eval_games=1,
            score_baselines=("random",),
        )
    )
    assert "scores" in report
    assert "random" in report["scores"]
    assert report["metadata"]["integrity"]["promotion_eligible"] is False


def test_confidence_weighting_smoke() -> None:
    game = FourInARowGame()
    state = game.initial_state()
    example = SearchDataExample(
        game="4 in a Row",
        teacher="smoke",
        player_id=0,
        turn=0,
        observation=game.observation_tensor(state, 0),
        legal_mask=game.legal_actions_mask(state),
        policy_target=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        value_target=0.0,
        selected_action=3,
        action_values=[-0.5, -0.1, 0.0, 0.9, 0.1, -0.2, -0.4],
        sample_weight=2.0,
    )
    weighted = apply_confidence_weights([example])
    assert weighted[0].sample_weight > example.sample_weight
    assert weighted[0].sample_weight == 4.0
    assert weighted[0].metadata["confidence_spread"] == 1.4
    assert weighted[0].metadata["confidence_weight_multiplier"] == 2.0

    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "source.jsonl"
        output = Path(tmp) / "weighted.jsonl"
        source.write_text(json.dumps(asdict(example)) + "\n", encoding="utf-8")
        count = write_confidence_weighted_dataset(source, output)
        sidecar = Path(f"{output}.provenance.json")
        provenance = json.loads(sidecar.read_text(encoding="utf-8"))

    assert count == 1
    assert provenance["role"] == "train"
    assert provenance["held_out"] is False
    assert provenance["hash_split"] is False
    assert provenance["promotion_ready"] is False
    assert provenance["dataset_sha256"]
    assert provenance["source_dataset_sha256"]


def test_metric_shape_checks() -> None:
    assert policy_topk_accuracy([[0.1, 0.9]], [[0.0, 1.0]], k=1) == 1.0
    assert value_mae([0.0, 1.0], [1.0, 1.0]) == 0.5
    try:
        policy_topk_accuracy([[0.1]], [[0.0], [1.0]], k=1)
    except ValueError:
        pass
    else:
        raise AssertionError("policy_topk_accuracy should reject mismatched batches")
    try:
        policy_topk_accuracy([[]], [[]], k=1)
    except ValueError:
        pass
    else:
        raise AssertionError("policy_topk_accuracy should reject empty policy vectors")
    try:
        value_mae([], [1.0])
    except ValueError:
        pass
    else:
        raise AssertionError("value_mae should reject mismatched batches")


def test_baseline_experiment_smoke() -> None:
    report = run_baselines(
        BaselineExperimentConfig(
            rows=4,
            cols=4,
            connect=4,
            games_per_pair=1,
            opponent_key="random",
            seed=7,
        )
    )
    assert "random" in report["results"]
    assert "alphabeta" in report["results"]
    assert report["metadata"]["integrity"]["promotion_eligible"] is False


def test_dataset_audit_smoke() -> None:
    game = FourInARowGame()
    state = game.initial_state()
    example = SearchDataExample(
        game="4 in a Row",
        teacher="smoke",
        player_id=0,
        turn=0,
        observation=game.observation_tensor(state, 0),
        legal_mask=game.legal_actions_mask(state),
        policy_target=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        value_target=0.5,
        selected_action=3,
        metadata={
            "teacher_label_integrity": "belief_required_or_perfect_information",
            "target_source": "action_values",
            "tags": ["tactical"],
        },
        action_values=[-0.1, 0.0, 0.1, 0.9, None, 0.2, -0.2],
        sample_weight=1.5,
    )
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "search.jsonl"
        path.write_text(json.dumps(asdict(example)) + "\n", encoding="utf-8")
        report = audit_dataset(path)
    assert report["example_count"] == 1
    assert report["selected_action_integrity"]["selected_action_legal"] == 1
    assert report["tag_counts"]["tactical"] == 1


def test_score_explainer_smoke() -> None:
    report = explain_score_payload(
        {
            "game": "four_in_a_row",
            "candidate": "heuristic",
            "suite": "smoke",
            "profile": "tiny",
            "seed": 1,
            "total_games": 1,
            "wins": 1,
            "losses": 0,
            "draws": 0,
            "avg_reward": 1.0,
            "avg_rank": 1.0,
            "top_reward_rate": 1.0,
            "clean_game_rate": 1.0,
            "avg_decision_ms": 1.0,
            "p95_decision_ms": 1.0,
            "reward_per_avg_decision_ms": 1.0,
            "gates": [{"name": "clean_game_rate", "passed": True}],
            "opponents": [],
            "metadata": {
                "integrity": {
                    "strict": True,
                    "promotion_eligible": False,
                    "profile": "tiny",
                }
            },
        }
    )
    classification = report["classification"]
    assert classification["promotion_evidence"] is False
    assert any("tiny" in item for item in classification["non_promotion_evidence"])


def test_dqn_optional_smoke() -> None:
    if not torch_available():
        return
    summary = train_dqn(
        DQNConfig(
            rows=4,
            cols=4,
            connect=4,
            episodes=1,
            batch_size=1,
            min_replay_size=1,
            target_update_interval=1,
            max_steps_per_episode=4,
            seed=8,
        )
    )
    assert summary.episodes == 1
    assert summary.updates >= 1


def run_smoke_tests() -> dict[str, Any]:
    checks = [
        test_course_docs_exist,
        test_learning_ladder_registry,
        test_game_metric_profiles_smoke,
        test_game_probe_smoke,
        test_env_step_and_state_key,
        test_tabular_q_smoke,
        test_model_scoring_smoke,
        test_sarsa_smoke,
        test_linear_q_smoke,
        test_mcts_self_play_smoke,
        test_confidence_weighting_smoke,
        test_metric_shape_checks,
        test_baseline_experiment_smoke,
        test_dataset_audit_smoke,
        test_score_explainer_smoke,
        test_dqn_optional_smoke,
    ]
    passed: list[str] = []
    for check in checks:
        check()
        passed.append(check.__name__)
    return {
        "status": "ok",
        "checks": passed,
        "torch_available": torch_available(),
        "experiments": [asdict(spec) for spec in list_experiments()],
        "models": [asdict(spec) for spec in list_models()],
    }


def main() -> None:
    print(json.dumps(run_smoke_tests(), indent=2))


if __name__ == "__main__":
    main()
