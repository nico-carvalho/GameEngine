"""Shared candidate scoring, repeat penalties and bounded lookahead decisions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from games.solitaire.evaluation import (
    evaluate_non_terminal,
    repeat_penalty_for_counts,
)
from games.solitaire.state import (
    POSITION_REPEAT_LOSS_THRESHOLD,
    SolitaireAction,
    SolitaireState,
)
from games.solitaire.strategy import (
    DIRECT_FOUNDATION_ACTIONS,
    SETUP_ACTIONS,
    _foundation_action_reveals_hidden,
    _is_safe_foundation_action,
    adjusted_action_score,
    solitaire_action_priority,
    solitaire_dominance_actions,
    solitaire_pruned_search_actions,
)

if TYPE_CHECKING:
    from games.solitaire.game import SolitaireGame
from games.solitaire.placement import _tableau_targets_for_card
from games.solitaire.strategy import priority_key

_DIRECT_FOUNDATION_ACTIONS = DIRECT_FOUNDATION_ACTIONS
_SETUP_ACTIONS = SETUP_ACTIONS
_ACTION_INFO_DIRECT = 0
_ACTION_INFO_REVEALS_HIDDEN = 1
_ACTION_INFO_CREATES_EMPTY = 2
_ActionScoreInfo = tuple[bool, bool, bool]


def heuristic_action_score(
    game: SolitaireGame,
    state: SolitaireState,
    player_id: int,
    action: SolitaireAction,
    evaluator: Any | None,
    action_context: Any,
) -> float | None:
    weights = None
    if evaluator is not None:
        game_key = getattr(evaluator, "_heuristic_game_key", None)
        evaluator_weights = getattr(evaluator, "_heuristic_weights", None)
        if game_key != "solitaire" or not isinstance(evaluator_weights, dict):
            return None
        weights = evaluator_weights
    if not isinstance(action_context, dict):
        return None
    before_progress = action_context.get("before_progress")
    action_info = action_context.get("action_info", {})
    info = action_info.get(action)
    if not isinstance(before_progress, set) or not isinstance(info, tuple) or len(info) != 3:
        return None

    undo = game._apply_action_without_recording(state, action)
    try:
        is_won = state.is_won
        _, _, exact_after, public_after, repeat_loss = game._candidate_repeat_counts(
            state, is_won=is_won
        )
        value_after_action = game._candidate_value_after_unrecorded_action(
            state,
            player_id,
            weights=weights,
            is_won=is_won,
            exact_after=exact_after,
            public_after=public_after,
            repeat_loss=repeat_loss,
        )
        repeated = exact_after > 1 or public_after > 1
        unlocked_progress: frozenset[tuple] = frozenset()
        direct = info[_ACTION_INFO_DIRECT]
        if not direct and action.kind in _SETUP_ACTIONS and not state.is_lost and not repeat_loss:
            after_progress = game._immediate_progress_signatures(state)
            ignored = game._ignored_inverse_progress_signature(state, action)
            if ignored is not None:
                after_progress.discard(ignored)
            unlocked_progress = frozenset(after_progress - before_progress)
        return game._score_action_heuristic(
            value_after_action,
            action,
            repeated=repeated,
            unlocked_progress=unlocked_progress,
            info=info,
        )
    finally:
        game.undo_action(state, undo)


def _candidate_repeat_counts(
    game: SolitaireGame,
    state: SolitaireState,
    *,
    is_won: bool,
) -> tuple[int, int, int, int, bool]:
    key, public_key = state.position_keys()
    exact_before = state.seen_positions.get(key, 0)
    public_before = state.seen_public_positions.get(public_key, 0)
    should_record = not is_won and state.turn < game.max_game_length
    if not should_record:
        return exact_before, public_before, exact_before, public_before, False
    exact_after = exact_before + 1
    public_after = public_before + 1
    repeat_loss = exact_after >= POSITION_REPEAT_LOSS_THRESHOLD and state.lost_reason is None
    return exact_before, public_before, exact_after, public_after, repeat_loss


def _candidate_value_after_unrecorded_action(
    game: SolitaireGame,
    state: SolitaireState,
    player_id: int,
    *,
    weights: dict[str, float] | None,
    is_won: bool,
    exact_after: int,
    public_after: int,
    repeat_loss: bool,
) -> float:
    if is_won:
        return 1.0
    if state.is_lost or repeat_loss or state.turn >= game.max_game_length:
        return -1.0
    if not game._has_legal_actions_no_terminal_check(state):
        return -1.0
    value = evaluate_non_terminal(
        game,
        state,
        player_id,
        weights=weights,
        apply_repeat_penalty=False,
    )
    value -= repeat_penalty_for_counts(exact_after, public_after)
    return max(-1.0, min(1.0, value))


def action_heuristic(
    game: SolitaireGame,
    state: SolitaireState,
    player_id: int,
    action: SolitaireAction,
    value_after_action: float,
) -> float:
    before_progress = game._immediate_progress_signatures(state)
    direct = game._is_direct_agent_progress(state, action)
    repeated, unlocked_progress = game._agent_action_effects(
        state,
        action,
        before_progress,
        direct,
    )
    info = game._action_score_info(state, action, direct=direct)
    return game._score_action_heuristic(
        value_after_action,
        action,
        repeated=repeated,
        unlocked_progress=unlocked_progress,
        info=info,
    )


def action_heuristic_context(
    game: SolitaireGame,
    state: SolitaireState,
    player_id: int,
    actions: list[SolitaireAction],
) -> dict[str, Any] | None:
    before_progress = game._immediate_progress_signatures(state)
    return {
        "before_progress": before_progress,
        "action_info": {action: game._action_score_info(state, action) for action in actions},
    }


def action_heuristic_from_context(
    game: SolitaireGame,
    state_after_action: SolitaireState,
    player_id: int,
    action: SolitaireAction,
    value_after_action: float,
    context: Any,
) -> float | None:
    if not isinstance(context, dict):
        return None
    before_progress = context.get("before_progress")
    action_info = context.get("action_info", {})
    info = action_info.get(action)
    if not isinstance(before_progress, set) or not isinstance(info, tuple) or len(info) != 3:
        return None
    key, public_key = state_after_action.position_keys()
    repeated = (
        state_after_action.seen_positions.get(key, 0) > 1
        or state_after_action.seen_public_positions.get(public_key, 0) > 1
    )
    unlocked_progress: frozenset[tuple] = frozenset()
    direct = info[_ACTION_INFO_DIRECT]
    if not direct and action.kind in _SETUP_ACTIONS and not state_after_action.is_lost:
        after_progress = game._immediate_progress_signatures(state_after_action)
        ignored = game._ignored_inverse_progress_signature(state_after_action, action)
        if ignored is not None:
            after_progress.discard(ignored)
        unlocked_progress = frozenset(after_progress - before_progress)
    return game._score_action_heuristic(
        value_after_action,
        action,
        repeated=repeated,
        unlocked_progress=unlocked_progress,
        info=info,
    )


def _score_action_heuristic(
    game: SolitaireGame,
    value_after_action: float,
    action: SolitaireAction,
    *,
    repeated: bool,
    unlocked_progress: frozenset[tuple],
    info: _ActionScoreInfo,
) -> float:
    direct = info[_ACTION_INFO_DIRECT]
    reveals_hidden = info[_ACTION_INFO_REVEALS_HIDDEN]
    creates_empty = info[_ACTION_INFO_CREATES_EMPTY]
    return adjusted_action_score(
        value_after_action,
        action_kind=action.kind,
        moved_count=action.count,
        direct=direct,
        reveals_hidden=reveals_hidden,
        creates_empty=creates_empty,
        repeated=repeated,
        unlocked_progress=bool(unlocked_progress),
    )


def _action_score_info(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
    *,
    direct: bool | None = None,
) -> _ActionScoreInfo:
    reveals_hidden = game._tableau_move_reveals_hidden(state, action)
    creates_empty = game._tableau_move_creates_empty_column(state, action)
    if direct is None:
        direct = (
            action.kind in _DIRECT_FOUNDATION_ACTIONS
            or action.kind == "WASTE_TO_TABLEAU"
            or reveals_hidden
        )
    return (direct, reveals_hidden, creates_empty)


def policy_priors(
    game: SolitaireGame,
    state: SolitaireState,
    player_id: int,
    actions: list[SolitaireAction],
) -> dict[SolitaireAction, float]:
    if not actions:
        return {}
    priority = priority_key(state, game)
    scores = {action: float(priority(action)) for action in actions}
    total = sum(scores.values())
    if total <= 0.0:
        p = 1.0 / len(actions)
        return {action: p for action in actions}
    return {action: score / total for action, score in scores.items()}


def heuristic_forced_action(
    game: SolitaireGame,
    state: SolitaireState,
    player_id: int,
    actions: list[SolitaireAction],
) -> SolitaireAction | None:
    """Propagate only heuristic moves that cannot reduce future mobility."""
    del player_id
    if len(actions) == 1:
        return actions[0]
    safe = [action for action in actions if _is_safe_foundation_action(state, action)]
    if not safe:
        return None
    return max(
        safe,
        key=lambda action: (
            _foundation_action_reveals_hidden(state, action),
            solitaire_action_priority(state, action, game=game),
        ),
    )


def heuristic_lookahead_actions(
    game: SolitaireGame,
    state: SolitaireState,
    actions: list[SolitaireAction],
) -> list[SolitaireAction]:
    return solitaire_dominance_actions(state, actions, game=game)


def heuristic_should_lookahead(
    game: SolitaireGame,
    state: SolitaireState,
    greedy_action: SolitaireAction,
) -> bool:
    """Refine unsafe foundation commitments and true immediate cycles."""
    if greedy_action.kind in _DIRECT_FOUNDATION_ACTIONS and not _is_safe_foundation_action(
        state, greedy_action
    ):
        return True
    if greedy_action.kind != "TABLEAU_TO_TABLEAU":
        return False
    source = state.tableau[greedy_action.source_col]
    target = state.tableau[greedy_action.target_col]
    # Legal moves to an empty column start with a King. Moving the entire
    # source pile merely exchanges two interchangeable tableau columns.
    return len(source) == greedy_action.count and not target


def search_actions(
    game: SolitaireGame,
    state: SolitaireState,
    player_id: int,
    actions: list[SolitaireAction],
) -> list[SolitaireAction]:
    return solitaire_pruned_search_actions(state, player_id, actions, game=game)


def _agent_action_effects(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
    before_progress: set[tuple],
    direct: bool,
) -> tuple[bool, frozenset[tuple]]:
    undo = game._apply_action_without_recording(state, action)
    try:
        key, public_key = state.position_keys()
        count = state.seen_positions.get(key, 0)
        public_count = state.seen_public_positions.get(public_key, 0)
        repeated = count > 0 or public_count > 0
        unlocked_progress: frozenset[tuple] = frozenset()
        if not direct and action.kind in _SETUP_ACTIONS and not state.is_lost:
            after_progress = game._immediate_progress_signatures(state)
            ignored = game._ignored_inverse_progress_signature(state, action)
            if ignored is not None:
                after_progress.discard(ignored)
            unlocked_progress = frozenset(after_progress - before_progress)
        return repeated, unlocked_progress
    finally:
        game.undo_action(state, undo)


def _is_direct_agent_progress(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
) -> bool:
    return (
        action.kind in _DIRECT_FOUNDATION_ACTIONS
        or action.kind == "WASTE_TO_TABLEAU"
        or game._tableau_move_reveals_hidden(state, action)
    )


def _immediate_progress_signatures(game: SolitaireGame, state: SolitaireState) -> set[tuple]:
    if state.is_won or state.is_lost:
        return set()
    if state._progress_signatures_cache is not None:
        return set(state._progress_signatures_cache)

    signatures: set[tuple] = set()
    _, empty_targets, target_index = game._tableau_target_context(state)
    waste = state.top_waste()
    if waste is not None and game._can_move_to_foundation(state, waste):
        signatures.add(("foundation", "waste", waste.id))

    for source_col, col in enumerate(state.tableau):
        if not col:
            continue
        top = col[-1]
        if top.face_up and game._can_move_to_foundation(state, top.card):
            signatures.add(("foundation", "tableau", source_col, top.card.id))

        for start_idx in game._valid_tableau_sequence_starts(col):
            if start_idx == 0 or col[start_idx - 1].face_up:
                continue
            moving_card = col[start_idx].card
            count = len(col) - start_idx
            for target_col in _tableau_targets_for_card(
                moving_card, empty_targets, target_index, state.rules_variant
            ):
                if target_col == source_col:
                    continue
                signatures.add(
                    (
                        "reveal",
                        source_col,
                        target_col,
                        moving_card.id,
                        count,
                    )
                )
    state._progress_signatures_cache = frozenset(signatures)
    return signatures


def _ignored_inverse_progress_signature(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
) -> tuple | None:
    if action.kind != "FOUNDATION_TO_TABLEAU":
        return None
    if not state.tableau[action.target_col]:
        return None
    moved_card = state.tableau[action.target_col][-1].card
    return ("foundation", "tableau", action.target_col, moved_card.id)
