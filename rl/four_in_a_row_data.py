"""Compatibility imports for existing scripts, checkpoints and notebooks."""

from rl.games.four_in_a_row.augmentation import mirror_training_example as mirror_training_example
from rl.games.four_in_a_row.data import load_prepared_search_dataset as load_prepared_search_dataset
from rl.games.four_in_a_row.data import (
    prepare_search_training_examples as prepare_search_training_examples,
)
from rl.games.four_in_a_row.data import write_search_examples as write_search_examples
from rl.games.four_in_a_row.encoding import COLS as COLS
from rl.games.four_in_a_row.encoding import ROWS as ROWS
from rl.games.four_in_a_row.encoding import PreparedDataset as PreparedDataset
from rl.games.four_in_a_row.encoding import TrainingExample as TrainingExample
from rl.games.four_in_a_row.encoding import _convert_validated as _convert_validated
from rl.games.four_in_a_row.encoding import convert_search_example as convert_search_example
from rl.games.four_in_a_row.encoding import encode_state_planes as encode_state_planes
from rl.games.four_in_a_row.encoding import (
    planes_from_observation_tensor as planes_from_observation_tensor,
)
from rl.games.four_in_a_row.encoding import state_from_planes as state_from_planes
from rl.games.four_in_a_row.encoding import validate_search_example as validate_search_example
from rl.games.four_in_a_row.tactics import _argmax as _argmax
from rl.games.four_in_a_row.tactics import _tactical_action_values as _tactical_action_values
from rl.games.four_in_a_row.tactics import _tactical_target as _tactical_target
from rl.games.four_in_a_row.tactics import _tactical_value_target as _tactical_value_target
from rl.games.four_in_a_row.tactics import (
    generate_tactical_search_examples as generate_tactical_search_examples,
)
from rl.games.four_in_a_row.tactics import (
    is_tactical_training_example as is_tactical_training_example,
)
from rl.games.four_in_a_row.tactics import move_allows_reply_win as move_allows_reply_win
from rl.games.four_in_a_row.tactics import (
    search_example_with_tactical_policy_target as search_example_with_tactical_policy_target,
)
from rl.games.four_in_a_row.tactics import (
    with_tactical_policy_target as with_tactical_policy_target,
)
