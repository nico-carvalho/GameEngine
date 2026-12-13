"""Experiment and model registry for the 4IR RL learning ladder."""

from __future__ import annotations

from dataclasses import dataclass

PRODUCTION_MODEL_KEY = "rl"


@dataclass(frozen=True)
class ExperimentSpec:
    key: str
    module: str
    stage: int
    description: str


@dataclass(frozen=True)
class ModelSpec:
    key: str
    stage: int
    description: str
    production_candidate: bool = False


_EXPERIMENTS: dict[str, ExperimentSpec] = {}
_MODELS: dict[str, ModelSpec] = {}


def register_experiment(spec: ExperimentSpec) -> None:
    _EXPERIMENTS[spec.key] = spec


def register_model(spec: ModelSpec) -> None:
    _MODELS[spec.key] = spec


def get_experiment(key: str) -> ExperimentSpec:
    return _EXPERIMENTS[key]


def list_experiments() -> list[ExperimentSpec]:
    return sorted(_EXPERIMENTS.values(), key=lambda spec: (spec.stage, spec.key))


def list_models() -> list[ModelSpec]:
    return sorted(_MODELS.values(), key=lambda spec: (spec.stage, spec.key))


def _register_defaults() -> None:
    for spec in [
        ExperimentSpec(
            "exp_000_game_probe",
            "rl.learn.experiments.exp_000_game_probe",
            0,
            "Inspect game environment contracts before RL",
        ),
        ExperimentSpec(
            "exp_001_random",
            "rl.learn.experiments.exp_001_random",
            0,
            "Baseline ladder: random, heuristic, MCTS, AlphaBeta",
        ),
        ExperimentSpec(
            "exp_002_metric_matrix",
            "rl.learn.experiments.exp_002_metric_matrix",
            0,
            "Canonical cross-game scorecard matrix",
        ),
        ExperimentSpec(
            "exp_003_dataset_audit",
            "rl.learn.experiments.exp_003_dataset_audit",
            0,
            "Audit search-supervised datasets and provenance",
        ),
        ExperimentSpec(
            "exp_004_score_explainer",
            "rl.learn.experiments.exp_004_score_explainer",
            0,
            "Explain scorecard fields and promotion relevance",
        ),
        ExperimentSpec(
            "exp_010_tabular_q",
            "rl.learn.experiments.exp_010_tabular_q",
            1,
            "Tiny-board tabular Q-learning",
        ),
        ExperimentSpec(
            "exp_011_tabular_sarsa",
            "rl.learn.experiments.exp_011_tabular_sarsa",
            2,
            "Tiny-board SARSA and Expected SARSA",
        ),
        ExperimentSpec(
            "exp_015_linear_q",
            "rl.learn.experiments.exp_015_linear_q",
            3,
            "Feature-based linear Q-learning",
        ),
        ExperimentSpec(
            "exp_020_dqn",
            "rl.learn.experiments.exp_020_dqn",
            4,
            "DQN with replay and target network",
        ),
        ExperimentSpec(
            "exp_021_double_dqn",
            "rl.learn.experiments.exp_021_double_dqn",
            5,
            "Double DQN target selection",
        ),
        ExperimentSpec(
            "exp_030_search_imitation",
            "rl.learn.experiments.exp_030_search_imitation",
            6,
            "Supervised policy/value imitation from search data",
        ),
        ExperimentSpec(
            "exp_035_confidence_weighted",
            "rl.learn.experiments.exp_035_confidence_weighted",
            8,
            "Confidence-weighted search-data preparation",
        ),
        ExperimentSpec(
            "exp_039_mcts",
            "rl.learn.experiments.exp_039_mcts",
            9,
            "Plain MCTS visit-target self-play",
        ),
        ExperimentSpec(
            "exp_040_neural_mcts",
            "rl.learn.experiments.exp_040_neural_mcts",
            10,
            "MCTS with neural value or policy/value guidance",
        ),
        ExperimentSpec(
            "exp_050_az_selfplay",
            "rl.learn.experiments.exp_050_az_selfplay",
            11,
            "AlphaZero-style self-play data pass",
        ),
    ]:
        register_experiment(spec)

    for model_spec in [
        ModelSpec("q_tabular_4x4", 1, "Tabular Q-learning on 4x4 connect-4"),
        ModelSpec("sarsa_tabular_4x4", 2, "On-policy tabular SARSA on 4x4 connect-4"),
        ModelSpec("expected_sarsa_tabular_4x4", 2, "Expected SARSA on 4x4 connect-4"),
        ModelSpec("q_linear_6x7", 3, "Linear action-value model with hand-written features"),
        ModelSpec("dqn_6x7", 4, "DQN over board planes with legal-action masking"),
        ModelSpec("double_dqn_6x7", 5, "Double DQN over board planes"),
        ModelSpec("imit_policy_ab_d4", 6, "Policy imitation from AlphaBeta depth-4 labels"),
        ModelSpec("pv_resnet_ab_d4", 7, "Policy/value network from AlphaBeta depth-4 labels"),
        ModelSpec("pv_resnet_ab_d5d6", 7, "Policy/value network from deeper AlphaBeta labels"),
        ModelSpec(
            "pv_resnet_conf_weighted", 8, "Confidence-weighted policy/value search learning", True
        ),
        ModelSpec("neural_mcts_pv", 10, "MCTS using a trained policy/value network"),
        ModelSpec("az_selfplay_v1", 11, "AlphaZero-style neural-MCTS self-play loop"),
    ]:
        register_model(model_spec)


_register_defaults()
