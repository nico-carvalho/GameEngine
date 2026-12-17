"""Compute sample weight and tags together with one tactical pass."""

from typing import Any

from engine.game import Game


def target_features(
    game: Game,
    state: Any,
    action_values: list[float | None] | None,
) -> tuple[list[str], float]:
    tags: list[str] = []
    legal = game.legal_actions(state)
    if game.forced_action(state, game.current_player(state), legal) is not None:
        tags.append("tactical")
    if _unsafe_actions(game, state, legal):
        tags.append("hard_negative")
    finite_values = [v for v in (action_values or []) if v is not None]
    if finite_values and max(finite_values) - min(finite_values) >= 0.75:
        tags.append("value_spread")
    weight = (
        4.0
        if "tactical" in tags
        else 2.0
        if "hard_negative" in tags
        else 1.5
        if "value_spread" in tags
        else 1.0
    )
    return tags, weight


def _unsafe_actions(
    game: Game,
    state: Any,
    legal: list[Any],
) -> set[Any]:
    unsafe: set[Any] = set()
    for action in legal:
        undo = game.apply_action(state, action)
        try:
            if (
                not game.is_terminal(state)
                and game.forced_action(
                    state,
                    game.current_player(state),
                    game.legal_actions(state),
                )
                is not None
            ):
                unsafe.add(action)
        finally:
            game.undo_action(state, undo)
    return unsafe
