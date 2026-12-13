"""4 in a Row RL dataset conversion, augmentation, and tactical generation."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from games.four_in_a_row.game import FourInARowGame
from games.four_in_a_row.state import FourInARowState
from rl.provenance import learning_schema, validate_learning_examples
from rl.search_data import SearchDataExample, read_search_data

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


def prepare_search_training_examples(
    examples: list[SearchDataExample],
    *,
    mirror_augment: bool,
    tactical_oversample: int,
    tactical_target_override: bool,
) -> PreparedDataset:
    validate_learning_examples(examples, "four_in_a_row")
    prepared: list[TrainingExample] = []
    tactical_count = 0
    for example in examples:
        converted = _convert_validated(example)
        variants = [converted]
        if mirror_augment:
            variants.append(mirror_training_example(converted))
        for variant in variants:
            if tactical_target_override:
                variant = with_tactical_policy_target(variant)
            if variant.legal_mask is None or any(
                p and not legal for p, legal in zip(variant.policy, variant.legal_mask, strict=True)
            ):
                raise ValueError(f"turn {example.turn}: illegal transformed target")
            is_tactical = is_tactical_training_example(variant)
            if is_tactical:
                tactical_count += 1
            if tactical_oversample > 0 and is_tactical:
                variant = TrainingExample(
                    planes=variant.planes,
                    policy=variant.policy,
                    value=variant.value,
                    legal_mask=variant.legal_mask,
                    sample_weight=variant.sample_weight * (1.0 + tactical_oversample),
                    value_weight=variant.value_weight,
                )
            prepared.append(variant)
    return PreparedDataset(
        examples=prepared,
        raw_examples=len(examples),
        tactical_examples=tactical_count,
    )


def load_prepared_search_dataset(
    path: str | Path,
    *,
    mirror_augment: bool,
    tactical_oversample: int,
    tactical_target_override: bool,
) -> PreparedDataset:
    return prepare_search_training_examples(
        read_search_data(path),
        mirror_augment=mirror_augment,
        tactical_oversample=tactical_oversample,
        tactical_target_override=tactical_target_override,
    )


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


def search_example_with_tactical_policy_target(
    example: SearchDataExample,
) -> SearchDataExample:
    """Return a search example with deterministic tactical policy targets baked in."""

    converted = convert_search_example(example)
    tactical = with_tactical_policy_target(converted)
    if tactical.policy == converted.policy:
        return example

    metadata = dict(example.metadata)
    metadata["tactical_target_override"] = True
    return replace(
        example,
        policy_target=tactical.policy,
        selected_action=_argmax(tactical.policy),
        metadata=metadata,
    )


def mirror_training_example(example: TrainingExample) -> TrainingExample:
    return TrainingExample(
        planes=[[list(reversed(row)) for row in plane] for plane in example.planes],
        policy=list(reversed(example.policy)),
        value=example.value,
        legal_mask=(list(reversed(example.legal_mask)) if example.legal_mask is not None else None),
        sample_weight=example.sample_weight,
        value_weight=example.value_weight,
    )


def is_tactical_training_example(example: TrainingExample) -> bool:
    game = FourInARowGame()
    state = state_from_planes(example.planes)
    legal = game.legal_actions(state)
    if game.forced_action(state, 0, legal) is not None:
        return True
    return any(move_allows_reply_win(game, state, action) for action in legal)


def with_tactical_policy_target(example: TrainingExample) -> TrainingExample:
    game = FourInARowGame()
    state = state_from_planes(example.planes)
    legal = game.legal_actions(state)
    forced = game.forced_action(state, 0, legal)
    if forced is not None:
        policy = [0.0] * COLS
        policy[forced] = 1.0
        return TrainingExample(
            example.planes,
            policy,
            example.value,
            example.legal_mask,
            example.sample_weight,
            example.value_weight,
        )

    safe = [action for action in legal if not move_allows_reply_win(game, state, action)]
    if safe and len(safe) < len(legal):
        total = sum(example.policy[action] for action in safe)
        policy = [0.0] * COLS
        if total > 0.0:
            for action in safe:
                policy[action] = example.policy[action] / total
        else:
            for action in safe:
                policy[action] = 1.0 / len(safe)
        return TrainingExample(
            example.planes,
            policy,
            example.value,
            example.legal_mask,
            example.sample_weight,
            example.value_weight,
        )

    return example


def move_allows_reply_win(
    game: FourInARowGame,
    state: FourInARowState,
    action: int,
) -> bool:
    undo = game.apply_action(state, action)
    try:
        if game.is_terminal(state):
            return False
        return bool(game._winning_columns_for_player(state, state.current))
    finally:
        game.undo_action(state, undo)


def generate_tactical_search_examples(
    *,
    count: int,
    seed: int | None,
    max_random_plies: int = 18,
) -> list[SearchDataExample]:
    """Generate public 4IR tactical examples with deterministic targets."""

    rng = random.Random(seed)
    game = FourInARowGame(seed=seed)
    examples: list[SearchDataExample] = []
    attempts = 0
    while len(examples) < count and attempts < count * 200:
        attempts += 1
        state = game.initial_state()
        plies = rng.randint(0, max_random_plies)
        for _ in range(plies):
            legal = game.legal_actions(state)
            if not legal or game.is_terminal(state):
                break
            game.apply_action(state, rng.choice(legal))
        if game.is_terminal(state):
            continue

        player_id = game.current_player(state)
        legal = game.legal_actions(state)
        target = _tactical_target(game, state, legal)
        if target is None:
            continue
        policy = [0.0] * COLS
        for action in target:
            policy[action] = 1.0 / len(target)
        value_target = _tactical_value_target(game, state, player_id, target)
        tags = ["tactical"]
        if any(move_allows_reply_win(game, state, action) for action in legal):
            tags.append("hard_negative")
        examples.append(
            SearchDataExample(
                game=game.name,
                teacher="tactical_generator",
                player_id=player_id,
                turn=sum(1 for row in state.grid for cell in row if cell),
                observation=game.observation_tensor(state, player_id),
                legal_mask=game.legal_actions_mask(state),
                policy_target=policy,
                value_target=value_target,
                selected_action=target[0],
                root_value=value_target,
                search_nodes=0,
                search_simulations=0,
                search_elapsed_sec=0.0,
                metadata={
                    **learning_schema("four_in_a_row"),
                    "kind": "tactical",
                    "tags": tags,
                    "value_source": "search_bootstrap",
                    "value_perspective": "root_player_utility",
                },
                action_values=_tactical_action_values(game, state),
                sample_weight=4.0
                if game.forced_action(state, player_id, legal) is not None
                else 2.0,
            )
        )
    if len(examples) < count:
        raise RuntimeError(
            f"Generated only {len(examples)} tactical examples after {attempts} attempts"
        )
    return examples


def write_search_examples(path: str | Path, examples: list[SearchDataExample]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(asdict(example), separators=(",", ":")) + "\n")


def _argmax(values: Sequence[float]) -> int:
    return max(range(len(values)), key=lambda idx: values[idx])


def _tactical_target(
    game: FourInARowGame,
    state: FourInARowState,
    legal: list[int],
) -> list[int] | None:
    forced = game.forced_action(state, game.current_player(state), legal)
    if forced is not None:
        return [forced]
    safe = [action for action in legal if not move_allows_reply_win(game, state, action)]
    if safe and len(safe) < len(legal):
        center = (state.cols - 1) / 2.0
        return [min(safe, key=lambda action: abs(action - center))]
    return None


def _tactical_value_target(
    game: FourInARowGame,
    state: FourInARowState,
    player_id: int,
    target: list[int],
) -> float:
    best = -1.0
    for action in target:
        undo = game.apply_action(state, action)
        try:
            if game.is_terminal(state):
                value = 2.0 * game.rewards(state).get(player_id, 0.5) - 1.0
            else:
                value = game.heuristic(state, player_id)
            best = max(best, value)
        finally:
            game.undo_action(state, undo)
    return max(-1.0, min(1.0, best))


def _tactical_action_values(
    game: FourInARowGame,
    state: FourInARowState,
) -> list[float | None]:
    values: list[float | None] = [None] * COLS
    player_id = game.current_player(state)
    for action in game.legal_actions(state):
        undo = game.apply_action(state, action)
        try:
            if game.is_terminal(state):
                values[action] = 2.0 * game.rewards(state).get(player_id, 0.5) - 1.0
            elif game._winning_columns_for_player(state, state.current):
                values[action] = -1.0
            else:
                values[action] = game.heuristic(state, player_id)
        finally:
            game.undo_action(state, undo)
    return values
