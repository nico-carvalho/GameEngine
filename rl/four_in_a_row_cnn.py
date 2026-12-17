"""Compatibility imports for existing scripts, checkpoints and notebooks."""

from rl.games.four_in_a_row.checkpoints import FourInARowCheckpoint as FourInARowCheckpoint
from rl.games.four_in_a_row.checkpoints import _checkpoint_payload as _checkpoint_payload
from rl.games.four_in_a_row.checkpoints import _load_checkpoint as _load_checkpoint
from rl.games.four_in_a_row.checkpoints import _save_checkpoint as _save_checkpoint
from rl.games.four_in_a_row.checkpoints import _write_history as _write_history
from rl.games.four_in_a_row.config import (
    FourInARowSearchTrainingConfig as FourInARowSearchTrainingConfig,
)
from rl.games.four_in_a_row.config import FourInARowTrainingConfig as FourInARowTrainingConfig
from rl.games.four_in_a_row.config import latest_checkpoint_path as latest_checkpoint_path
from rl.games.four_in_a_row.data import (
    prepare_search_training_examples as prepare_search_training_examples,
)
from rl.games.four_in_a_row.encoding import TrainingExample as TrainingExample
from rl.games.four_in_a_row.encoding import encode_state_planes as encode_state_planes
from rl.games.four_in_a_row.encoding import (
    planes_from_observation_tensor as planes_from_observation_tensor,
)
from rl.games.four_in_a_row.imitation import _evaluate_search_dataset as _evaluate_search_dataset
from rl.games.four_in_a_row.imitation import _selection_score as _selection_score
from rl.games.four_in_a_row.imitation import (
    _split_raw_search_examples as _split_raw_search_examples,
)
from rl.games.four_in_a_row.imitation import _train_search_epoch as _train_search_epoch
from rl.games.four_in_a_row.imitation import (
    train_four_in_a_row_from_search_data as train_four_in_a_row_from_search_data,
)
from rl.games.four_in_a_row.inference import InferenceSnapshot as InferenceSnapshot
from rl.games.four_in_a_row.inference import (
    load_four_in_a_row_policy_fn as load_four_in_a_row_policy_fn,
)
from rl.games.four_in_a_row.inference import (
    load_four_in_a_row_policy_value_fn as load_four_in_a_row_policy_value_fn,
)
from rl.games.four_in_a_row.inference import (
    load_four_in_a_row_state_policy_fn as load_four_in_a_row_state_policy_fn,
)
from rl.games.four_in_a_row.inference import load_snapshot as load_snapshot
from rl.games.four_in_a_row.models import MODEL_TINY as MODEL_TINY
from rl.games.four_in_a_row.models import build_four_in_a_row_model as build_four_in_a_row_model
from rl.games.four_in_a_row.optimization import _legal_mask_tensor as _legal_mask_tensor
from rl.games.four_in_a_row.optimization import _require_torch as _require_torch
from rl.games.four_in_a_row.optimization import _sample_weight_tensor as _sample_weight_tensor
from rl.games.four_in_a_row.optimization import _weighted_mean as _weighted_mean
from rl.games.four_in_a_row.self_play import _append_game_summaries as _append_game_summaries
from rl.games.four_in_a_row.self_play import _evaluate_vs_heuristic as _evaluate_vs_heuristic
from rl.games.four_in_a_row.self_play import _generate_games as _generate_games
from rl.games.four_in_a_row.self_play import _GeneratedBatch as _GeneratedBatch
from rl.games.four_in_a_row.self_play import _heuristic_policy as _heuristic_policy
from rl.games.four_in_a_row.self_play import _model_policy as _model_policy
from rl.games.four_in_a_row.self_play import _PendingExample as _PendingExample
from rl.games.four_in_a_row.self_play import _sample_policy as _sample_policy
from rl.games.four_in_a_row.self_play import _softmax_legal as _softmax_legal
from rl.games.four_in_a_row.self_play import _train_steps as _train_steps
from rl.games.four_in_a_row.self_play import train_four_in_a_row as train_four_in_a_row
