"""Tactical positions and target construction."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import replace

from games.four_in_a_row.game import FourInARowGame
from games.four_in_a_row.state import FourInARowState
from rl.games.four_in_a_row.encoding import (
    COLS,
    TrainingExample,
    convert_search_example,
    state_from_planes,
)
from rl.provenance import learning_schema
from rl.search_data import SearchDataExample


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
