"""Heuristic-agent strategy policy kept separate from Klondike rules."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from games.solitaire.cards import Card
from games.solitaire.state import SolitaireAction, SolitaireState, _card_can_move_to_foundation

if TYPE_CHECKING:
    from games.solitaire.game import SolitaireGame

DIRECT_FOUNDATION_ACTIONS = frozenset({"WASTE_TO_FOUNDATION", "TABLEAU_TO_FOUNDATION"})
STOCK_FLOW_ACTIONS = frozenset({"DRAW_STOCK", "RESET_STOCK"})
SETUP_ACTIONS = frozenset({"TABLEAU_TO_TABLEAU", "FOUNDATION_TO_TABLEAU"})
ACTION_SCORE_BOUNDS = (-1.0, 1.0)


@dataclass(frozen=True)
class ActionStrategyWeights:
    foundation_progress: float = 0.18
    waste_to_tableau: float = 0.08
    reveal_hidden: float = 0.16
    unlock_progress: float = 0.10
    foundation_rollback: float = 0.22
    productive_foundation_rollback: float = 0.08
    unproductive_tableau_move: float = 0.18
    extra_moved_card: float = 0.015
    creates_empty_column: float = 0.04
    stock_flow: float = 0.01
    repeated_stock_flow: float = 0.30
    repeated_other: float = 0.20


DEFAULT_ACTION_STRATEGY = ActionStrategyWeights()


def adjusted_action_score(
    value_after_action: float,
    *,
    action_kind: str,
    moved_count: int,
    direct: bool,
    reveals_hidden: bool,
    creates_empty: bool,
    repeated: bool,
    unlocked_progress: bool,
    weights: ActionStrategyWeights = DEFAULT_ACTION_STRATEGY,
) -> float:
    """Apply named action guidance without depending on mutable game state."""
    score = value_after_action
    if action_kind in DIRECT_FOUNDATION_ACTIONS:
        score += weights.foundation_progress
    elif action_kind == "WASTE_TO_TABLEAU":
        score += weights.waste_to_tableau
    elif reveals_hidden:
        score += weights.reveal_hidden
    elif unlocked_progress:
        score += weights.unlock_progress

    if action_kind == "FOUNDATION_TO_TABLEAU":
        score -= (
            weights.productive_foundation_rollback
            if unlocked_progress
            else weights.foundation_rollback
        )
    elif action_kind == "TABLEAU_TO_TABLEAU" and not direct and not unlocked_progress:
        score -= weights.unproductive_tableau_move
        score -= weights.extra_moved_card * max(0, moved_count - 1)
        if creates_empty:
            score += weights.creates_empty_column
    elif action_kind in STOCK_FLOW_ACTIONS:
        score += weights.stock_flow

    if repeated:
        score -= (
            weights.repeated_stock_flow
            if action_kind in STOCK_FLOW_ACTIONS
            else weights.repeated_other
        )

    low, high = ACTION_SCORE_BOUNDS
    return max(low, min(high, score))


__all__ = [
    "ACTION_SCORE_BOUNDS",
    "DEFAULT_ACTION_STRATEGY",
    "DIRECT_FOUNDATION_ACTIONS",
    "SETUP_ACTIONS",
    "STOCK_FLOW_ACTIONS",
    "ActionStrategyWeights",
    "adjusted_action_score",
]


_SEARCH_NEUTRAL_TABLEAU_CAP = 6
_SEARCH_NEUTRAL_MOVE_COUNT_CAP = 3

# Priority tiers preserve the existing policy and tie order. A move's rank or
# count breaks ties within its tier; foundation safety/reveal bonuses are added.
_PRIORITY_PROGRESS = 6000
_PRIORITY_SAFE_FOUNDATION_BONUS = 2000
_PRIORITY_REVEAL_BONUS = 500
_PRIORITY_UNLOCK_FOUNDATION = 5000
_PRIORITY_USEFUL_WASTE = 4500
_PRIORITY_DRAW = 3500
_PRIORITY_EMPTY_COLUMN = 3000
_PRIORITY_TABLEAU = 1000
_PRIORITY_NEUTRAL_WASTE = 900
_PRIORITY_RESET = 600
_PRIORITY_GATED_FOUNDATION_BACK = 500
_PRIORITY_FOUNDATION_BACK = 10
_PRIORITY_FALLBACK = 1


def priority_key(
    state: SolitaireState, game: SolitaireGame | None, before_progress: set[tuple] | None = None
) -> Callable[[SolitaireAction], int]:
    """Reuse the pre-move progress set only within one ordering pass."""

    def score(action: SolitaireAction) -> int:
        nonlocal before_progress
        if (
            before_progress is None
            and game is not None
            and action.kind in {"WASTE_TO_TABLEAU", "FOUNDATION_TO_TABLEAU"}
        ):
            before_progress = game._immediate_progress_signatures(state)
        return solitaire_action_priority(state, action, game=game, before_progress=before_progress)

    return score


def solitaire_action_priority(
    state: SolitaireState,
    action: SolitaireAction,
    *,
    game: SolitaireGame | None = None,
    before_progress: set[tuple] | None = None,
) -> int:
    """Cheap public-information move priority used by Solitaire search hooks."""

    if action.kind in DIRECT_FOUNDATION_ACTIONS:
        safe_bonus = (
            _PRIORITY_SAFE_FOUNDATION_BONUS if _is_safe_foundation_action(state, action) else 0
        )
        reveal_bonus = (
            _PRIORITY_REVEAL_BONUS if _foundation_action_reveals_hidden(state, action) else 0
        )
        return (
            _PRIORITY_PROGRESS + safe_bonus + reveal_bonus + _foundation_action_rank(state, action)
        )
    if action.kind == "TABLEAU_TO_TABLEAU":
        if _tableau_move_reveals_hidden(state, action):
            return _PRIORITY_PROGRESS + min(action.count, 13)
        if _tableau_move_exposes_foundation_candidate(state, action):
            return _PRIORITY_UNLOCK_FOUNDATION + min(action.count, 13)
        if _tableau_move_creates_empty_column(state, action):
            return _PRIORITY_EMPTY_COLUMN + min(action.count, 13)
        return _PRIORITY_TABLEAU + min(action.count, 13)
    if action.kind == "WASTE_TO_TABLEAU":
        if game is None or _waste_to_tableau_is_useful(
            game,
            state,
            action,
            before_progress
            if before_progress is not None
            else game._immediate_progress_signatures(state),
        ):
            return _PRIORITY_USEFUL_WASTE
        return _PRIORITY_NEUTRAL_WASTE
    if action.kind == "DRAW_STOCK":
        return _PRIORITY_DRAW
    if action.kind == "RESET_STOCK":
        return _PRIORITY_RESET
    if action.kind == "FOUNDATION_TO_TABLEAU":
        if game is not None and _foundation_to_tableau_is_gated(
            game,
            state,
            action,
            before_progress
            if before_progress is not None
            else game._immediate_progress_signatures(state),
        ):
            return _PRIORITY_GATED_FOUNDATION_BACK
        return _PRIORITY_FOUNDATION_BACK
    return _PRIORITY_FALLBACK


def solitaire_dominance_actions(
    state: SolitaireState,
    actions: list[SolitaireAction],
    *,
    game: SolitaireGame,
) -> list[SolitaireAction]:
    """Search-only exact/conservative dominance reduction.

    Root heuristic scoring still receives every legal move. This helper is
    used only below the root of bounded look-ahead.
    """
    if not actions:
        return []
    selected = solitaire_pruned_search_actions(state, 0, actions, game=game)
    useful: list[SolitaireAction] = []
    empty_king_classes: set[tuple[int, int, int]] = set()
    for action in selected:
        if action.kind in STOCK_FLOW_ACTIONS and _action_would_repeat(game, state, action):
            continue
        if action.kind == "TABLEAU_TO_TABLEAU":
            source = state.tableau[action.source_col]
            target = state.tableau[action.target_col]
            if len(source) == action.count and not target:
                # Moving a complete King stack between empty columns only
                # permutes interchangeable columns.
                continue
            if not target and source:
                moving = source[-action.count].card
                key = (action.source_col, action.count, moving.id)
                if key in empty_king_classes:
                    continue
                empty_king_classes.add(key)
        useful.append(action)
    return sorted(
        _dedupe_actions(useful),
        key=priority_key(state, game),
        reverse=True,
    )


def solitaire_pruned_search_actions(
    state: SolitaireState,
    player_id: int,
    actions: list[SolitaireAction],
    *,
    game: SolitaireGame,
    neutral_cap: int = _SEARCH_NEUTRAL_TABLEAU_CAP,
) -> list[SolitaireAction]:
    """Return a conservative legal subset for explicit pruned search profiles."""

    if neutral_cap < 1:
        raise ValueError("neutral_cap must be >= 1")
    if not actions:
        return []

    before_progress = game._immediate_progress_signatures(state)
    direct_foundation: list[SolitaireAction] = []
    reveal_tableau: list[SolitaireAction] = []
    expose_foundation: list[SolitaireAction] = []
    useful_waste: list[SolitaireAction] = []
    stock_flow: list[SolitaireAction] = []
    empty_setup: list[SolitaireAction] = []
    gated_foundation_backtrack: list[SolitaireAction] = []
    neutral_by_pair: dict[tuple[int, int], SolitaireAction] = {}

    for action in actions:
        if action.kind in DIRECT_FOUNDATION_ACTIONS:
            direct_foundation.append(action)
            continue
        if action.kind in STOCK_FLOW_ACTIONS:
            stock_flow.append(action)
            continue
        if action.kind == "WASTE_TO_TABLEAU":
            if _waste_to_tableau_is_useful(game, state, action, before_progress):
                useful_waste.append(action)
            continue
        if action.kind == "FOUNDATION_TO_TABLEAU":
            if _foundation_to_tableau_is_gated(game, state, action, before_progress):
                gated_foundation_backtrack.append(action)
            continue
        if action.kind != "TABLEAU_TO_TABLEAU":
            continue
        if _tableau_move_reveals_hidden(state, action):
            reveal_tableau.append(action)
            continue
        if _tableau_move_exposes_foundation_candidate(state, action):
            expose_foundation.append(action)
            continue
        if _tableau_move_creates_empty_column(state, action):
            empty_setup.append(action)
            continue
        pair = (action.source_col, action.target_col)
        current = neutral_by_pair.get(pair)
        if current is None or action.count < current.count:
            neutral_by_pair[pair] = action

    fresh_stock_flow = [
        action for action in stock_flow if not _action_would_repeat(game, state, action)
    ]

    for progress_stage in (
        direct_foundation,
        reveal_tableau,
        expose_foundation,
        useful_waste,
        fresh_stock_flow,
    ):
        if progress_stage:
            return _dedupe_actions(progress_stage)

    selected: list[SolitaireAction] = []
    selected.extend(empty_setup)
    selected.extend(gated_foundation_backtrack)

    neutral = sorted(
        neutral_by_pair.values(),
        key=lambda action: (action.count, action.source_col, action.target_col),
    )
    short_neutral = [action for action in neutral if action.count <= _SEARCH_NEUTRAL_MOVE_COUNT_CAP]
    if short_neutral:
        neutral = short_neutral
    selected.extend(neutral[:neutral_cap])
    if not selected and stock_flow:
        selected.extend(stock_flow)

    if not any(action.kind not in STOCK_FLOW_ACTIONS for action in selected):
        fallback_non_stock = [
            action
            for action in sorted(
                actions,
                key=priority_key(state, game, before_progress),
                reverse=True,
            )
            if action.kind not in STOCK_FLOW_ACTIONS
        ]
        selected.extend(fallback_non_stock[:neutral_cap])

    if not selected:
        return sorted(
            actions,
            key=priority_key(state, game, before_progress),
            reverse=True,
        )[:neutral_cap]
    return _dedupe_actions(selected)


def _foundation_action_rank(state: SolitaireState, action: SolitaireAction) -> int:
    card = _foundation_action_card(state, action)
    return card.rank if card is not None else 0


def _foundation_action_card(
    state: SolitaireState,
    action: SolitaireAction,
) -> Card | None:
    if action.kind == "WASTE_TO_FOUNDATION":
        return state.top_waste()
    if action.kind == "TABLEAU_TO_FOUNDATION":
        return state.top_tableau_card(action.source_col)
    return None


def _foundation_action_reveals_hidden(
    state: SolitaireState,
    action: SolitaireAction,
) -> bool:
    if action.kind != "TABLEAU_TO_FOUNDATION":
        return False
    source = state.tableau[action.source_col]
    return len(source) >= 2 and not source[-2].face_up


def _is_safe_foundation_action(
    state: SolitaireState,
    action: SolitaireAction,
) -> bool:
    """Whether moving this card up cannot remove a needed tableau parent."""
    card = _foundation_action_card(state, action)
    if card is None or not _card_can_move_to_foundation(state, card):
        return False
    if card.rank <= 2:
        return True
    opposite_suits = ("clubs", "spades") if card.color == "red" else ("diamonds", "hearts")
    return all(len(state.foundations[suit]) >= card.rank - 1 for suit in opposite_suits)


def _waste_to_tableau_is_useful(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
    before_progress: set[tuple],
) -> bool:
    if action.kind != "WASTE_TO_TABLEAU" or not state.waste:
        return False
    if not state.tableau[action.target_col]:
        return True
    return bool(_unlocked_progress_after(game, state, action, before_progress))


def _foundation_to_tableau_is_gated(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
    before_progress: set[tuple],
) -> bool:
    if action.kind != "FOUNDATION_TO_TABLEAU":
        return False
    if _unlocked_progress_after(game, state, action, before_progress):
        return True
    return _current_position_is_repeated(state) and not _action_would_repeat(
        game,
        state,
        action,
    )


def _unlocked_progress_after(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
    before_progress: set[tuple],
) -> frozenset[tuple]:
    undo = game._apply_action_without_recording(state, action)
    try:
        if state.is_lost:
            return frozenset()
        after_progress = game._immediate_progress_signatures(state)
        ignored = _ignored_progress_signature_after_action(game, state, action)
        if ignored is not None:
            after_progress.discard(ignored)
        return frozenset(after_progress - before_progress)
    finally:
        game.undo_action(state, undo)


def _ignored_progress_signature_after_action(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
) -> tuple | None:
    ignored = game._ignored_inverse_progress_signature(state, action)
    if ignored is not None:
        return ignored
    if action.kind != "WASTE_TO_TABLEAU" or not state.tableau[action.target_col]:
        return None
    moved_card = state.tableau[action.target_col][-1].card
    return ("foundation", "tableau", action.target_col, moved_card.id)


def _current_position_is_repeated(state: SolitaireState) -> bool:
    key, public_key = state.position_keys()
    return (
        state.seen_positions.get(key, 0) > 1 or state.seen_public_positions.get(public_key, 0) > 1
    )


def _action_would_repeat(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
) -> bool:
    undo = game._apply_action_without_recording(state, action)
    try:
        key, public_key = state.position_keys()
        return (
            state.seen_positions.get(key, 0) > 0
            or state.seen_public_positions.get(public_key, 0) > 0
        )
    finally:
        game.undo_action(state, undo)


def _dedupe_actions(actions: list[SolitaireAction]) -> list[SolitaireAction]:
    deduped: list[SolitaireAction] = []
    for action in actions:
        if action not in deduped:
            deduped.append(action)
    return deduped


def _tableau_move_exposes_foundation_candidate(
    state: SolitaireState,
    action: SolitaireAction,
) -> bool:
    if action.kind != "TABLEAU_TO_TABLEAU":
        return False
    source = state.tableau[action.source_col]
    remaining = len(source) - action.count
    if remaining <= 0:
        return False
    exposed = source[remaining - 1]
    return exposed.face_up and _card_can_move_to_foundation(state, exposed.card)


def _tableau_move_reveals_hidden(
    state: SolitaireState,
    action: SolitaireAction,
) -> bool:
    if action.kind != "TABLEAU_TO_TABLEAU":
        return False
    source = state.tableau[action.source_col]
    return len(source) > action.count and not source[-action.count - 1].face_up


def _tableau_move_creates_empty_column(
    state: SolitaireState,
    action: SolitaireAction,
) -> bool:
    if action.kind != "TABLEAU_TO_TABLEAU":
        return False
    return len(state.tableau[action.source_col]) == action.count and bool(
        state.tableau[action.target_col]
    )
