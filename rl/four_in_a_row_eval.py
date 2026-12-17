"""Compatibility imports for existing scripts, checkpoints and notebooks."""

from rl.games.four_in_a_row.evaluation import DEFAULT_TACTICAL_PROBES as DEFAULT_TACTICAL_PROBES
from rl.games.four_in_a_row.evaluation import RLEvalReport as RLEvalReport
from rl.games.four_in_a_row.evaluation import TacticalProbe as TacticalProbe
from rl.games.four_in_a_row.evaluation import _argmax as _argmax
from rl.games.four_in_a_row.evaluation import _cross_entropy as _cross_entropy
from rl.games.four_in_a_row.evaluation import _finalize_tag_metrics as _finalize_tag_metrics
from rl.games.four_in_a_row.evaluation import _kl_divergence as _kl_divergence
from rl.games.four_in_a_row.evaluation import _topk as _topk
from rl.games.four_in_a_row.evaluation import (
    evaluate_four_in_a_row_checkpoint as evaluate_four_in_a_row_checkpoint,
)
