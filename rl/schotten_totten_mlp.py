"""Compatibility imports for existing scripts, checkpoints and notebooks."""

from rl.games.schotten_totten.data import ACTION_SIZE as ACTION_SIZE
from rl.games.schotten_totten.data import INPUT_SIZE as INPUT_SIZE
from rl.games.schotten_totten.data import SchottenTottenMLPConfig as SchottenTottenMLPConfig
from rl.games.schotten_totten.data import latest_checkpoint_path as latest_checkpoint_path
from rl.games.schotten_totten.data import validate_examples
from rl.games.schotten_totten.inference import (
    load_schotten_totten_policy_fn as load_schotten_totten_policy_fn,
)
from rl.games.schotten_totten.model import (
    SchottenTottenPolicyValueMLP as SchottenTottenPolicyValueMLP,
)
from rl.games.schotten_totten.training import SchottenCheckpoint as SchottenCheckpoint
from rl.games.schotten_totten.training import _save_checkpoint as _save_checkpoint
from rl.games.schotten_totten.training import _train_epoch as _train_epoch
from rl.games.schotten_totten.training import (
    train_schotten_totten_from_search_data as train_schotten_totten_from_search_data,
)

_validate_examples = validate_examples
