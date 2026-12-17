"""Compatibility imports for existing scripts, checkpoints and notebooks."""

from typing import Any

from rl.games.four_in_a_row.models import MODEL_RESNET as MODEL_RESNET
from rl.games.four_in_a_row.models import MODEL_TINY as MODEL_TINY
from rl.games.four_in_a_row.models import ResidualFourInARowCNN as ResidualFourInARowCNN
from rl.games.four_in_a_row.models import TinyFourInARowCNN as TinyFourInARowCNN
from rl.games.four_in_a_row.models import build_four_in_a_row_model as build_four_in_a_row_model


def __getattr__(name: str) -> Any:
    from rl.games.four_in_a_row import models

    return getattr(models, name)
