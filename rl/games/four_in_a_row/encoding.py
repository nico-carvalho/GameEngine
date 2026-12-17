"""Plane conversion and training examples."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from games.four_in_a_row.state import FourInARowState
from rl.provenance import validate_learning_examples
from rl.search_data import SearchDataExample

ROWS = 6
COLS = 7


@dataclass(frozen=True)
class TrainingExample:
    planes: list[list[list[float]]]
    policy: list[float]
    value: float
    legal_mask: list[int] | None = None
    sample_weight: float = 1.0
    value_weight: float = 1.0


@dataclass(frozen=True)
class PreparedDataset:
    examples: list[TrainingExample]
    raw_examples: int
    tactical_examples: int


def encode_state_planes(
    state: FourInARowState,
    player_id: int,
) -> list[list[list[float]]]:
    my_cell = player_id + 1
    opp_cell = 2 if player_id == 0 else 1
    mine: list[list[float]] = []
    opp: list[list[float]] = []
    for row in state.grid:
        mine.append([1.0 if cell == my_cell else 0.0 for cell in row])
        opp.append([1.0 if cell == opp_cell else 0.0 for cell in row])
    return [mine, opp]


def planes_from_observation_tensor(
    observation_tensor: Sequence[float],
    rows: int = ROWS,
    cols: int = COLS,
) -> list[list[list[float]]]:
    mine = [[0.0 for _ in range(cols)] for _ in range(rows)]
    opp = [[0.0 for _ in range(cols)] for _ in range(rows)]
    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        base = idx * 3
        mine[r][c] = float(observation_tensor[base + 1])
        opp[r][c] = float(observation_tensor[base + 2])
    return [mine, opp]


def state_from_planes(planes: list[list[list[float]]]) -> FourInARowState:
    grid = [[0] * COLS for _ in range(ROWS)]
    for row in range(ROWS):
        for col in range(COLS):
            if planes[0][row][col] > 0.5:
                grid[row][col] = 1
            elif planes[1][row][col] > 0.5:
                grid[row][col] = 2
    return FourInARowState(grid=grid, rows=ROWS, cols=COLS, connect=4, current=0)


def validate_search_example(example: SearchDataExample) -> None:
    validate_learning_examples([example], "four_in_a_row")
    if example.game not in {"4 in a Row", "four_in_a_row"}:
        raise ValueError(f"Expected 4 in a Row data, got {example.game!r}")
    if len(example.observation) < ROWS * COLS * 3:
        raise ValueError("4IR search example has invalid observation length")
    if len(example.legal_mask) != COLS:
        raise ValueError("4IR search example has invalid legal mask length")
    if len(example.policy_target) != COLS:
        raise ValueError("4IR search example has invalid policy length")


def convert_search_example(example: SearchDataExample) -> TrainingExample:
    validate_search_example(example)
    return _convert_validated(example)


def _convert_validated(example: SearchDataExample) -> TrainingExample:
    return TrainingExample(
        planes=planes_from_observation_tensor(example.observation, ROWS, COLS),
        policy=[float(v) for v in example.policy_target],
        value=float(example.value_target),
        legal_mask=[int(v) for v in example.legal_mask],
        sample_weight=float(example.sample_weight),
        value_weight=1.0
        if example.metadata.get("value_source") in {"terminal", "search_bootstrap"}
        else 0.0,
    )
