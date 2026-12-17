"""Cheap rollout policy for Klondike solitaire."""

from __future__ import annotations

import random
from typing import Any

from engine.game import Game
from games.solitaire.cards import SUITS
from games.solitaire.placement import (
    _tableau_target_context,
    _tableau_targets_for_card,
    _valid_tableau_sequence_starts,
)
from games.solitaire.state import (
    SolitaireAction,
    SolitaireState,
    _card_can_move_to_foundation,
)
from games.solitaire.strategy import (
    _PRIORITY_UNLOCK_FOUNDATION,
    _tableau_move_creates_empty_column,
    _tableau_move_exposes_foundation_candidate,
    priority_key,
)


def priority_actions(state: SolitaireState, game: Any) -> list[SolitaireAction]:
    """Return the highest-priority legal actions without building every move.

    This is the rollout analogue of Kingdomino's "best placement" shortcut:
    MCTS rollouts only need one high-priority legal move, while full root/tree
    search still receives the complete legal action set through
    ``legal_actions``.
    """

    best_score = -1
    candidates: list[SolitaireAction] = []
    score_action = priority_key(state, game)

    def add(action: SolitaireAction) -> None:
        nonlocal best_score, candidates
        score = score_action(action)
        if score > best_score:
            best_score = score
            candidates = [action]
        elif score == best_score:
            candidates.append(action)

    waste = state.top_waste()
    if waste is not None and _card_can_move_to_foundation(state, waste):
        add(SolitaireAction("WASTE_TO_FOUNDATION"))

    for source_col, col in enumerate(state.tableau):
        if not col:
            continue
        top = col[-1]
        if top.face_up and _card_can_move_to_foundation(state, top.card):
            add(SolitaireAction("TABLEAU_TO_FOUNDATION", source_col=source_col))

    tableau_targets, empty_targets, target_index = _tableau_target_context(state)
    sequence_starts = [_valid_tableau_sequence_starts(col) for col in state.tableau]

    for source_col, col in enumerate(state.tableau):
        for start_idx in sequence_starts[source_col]:
            if start_idx == 0 or col[start_idx - 1].face_up:
                continue
            count = len(col) - start_idx
            moving_card = col[start_idx].card
            for target_col in _tableau_targets_for_card(
                moving_card, empty_targets, target_index, state.rules_variant
            ):
                if target_col == source_col:
                    continue
                add(
                    SolitaireAction(
                        "TABLEAU_TO_TABLEAU",
                        source_col=source_col,
                        target_col=target_col,
                        count=count,
                    )
                )
    if best_score >= 6001:
        return candidates

    if waste is not None:
        for target_col in _tableau_targets_for_card(
            waste, empty_targets, target_index, state.rules_variant
        ):
            add(SolitaireAction("WASTE_TO_TABLEAU", target_col=target_col))

    for source_col, col in enumerate(state.tableau):
        for start_idx in sequence_starts[source_col]:
            count = len(col) - start_idx
            action_base = {
                "source_col": source_col,
                "count": count,
            }
            moving_card = col[start_idx].card
            for target_col in _tableau_targets_for_card(
                moving_card, empty_targets, target_index, state.rules_variant
            ):
                if target_col == source_col:
                    continue
                action = SolitaireAction(
                    "TABLEAU_TO_TABLEAU",
                    target_col=target_col,
                    **action_base,
                )
                if _tableau_move_exposes_foundation_candidate(state, action):
                    add(action)
    if best_score > _PRIORITY_UNLOCK_FOUNDATION:
        return candidates

    for source_col, col in enumerate(state.tableau):
        for start_idx in sequence_starts[source_col]:
            count = len(col) - start_idx
            moving_card = col[start_idx].card
            for target_col in _tableau_targets_for_card(
                moving_card, empty_targets, target_index, state.rules_variant
            ):
                if target_col == source_col:
                    continue
                action = SolitaireAction(
                    "TABLEAU_TO_TABLEAU",
                    source_col=source_col,
                    target_col=target_col,
                    count=count,
                )
                if _tableau_move_creates_empty_column(state, action):
                    add(action)

    if state.stock:
        add(SolitaireAction("DRAW_STOCK"))
    elif state.waste:
        add(SolitaireAction("RESET_STOCK"))
    if candidates:
        return candidates

    for source_col, col in enumerate(state.tableau):
        for start_idx in sequence_starts[source_col]:
            count = len(col) - start_idx
            moving_card = col[start_idx].card
            for target_col in _tableau_targets_for_card(
                moving_card, empty_targets, target_index, state.rules_variant
            ):
                if target_col == source_col:
                    continue
                add(
                    SolitaireAction(
                        "TABLEAU_TO_TABLEAU",
                        source_col=source_col,
                        target_col=target_col,
                        count=count,
                    )
                )
    if candidates:
        return candidates

    for suit_idx, suit in enumerate(SUITS):
        if not state.foundations[suit]:
            continue
        card = state.foundations[suit][-1]
        for target_col in _tableau_targets_for_card(
            card, empty_targets, target_index, state.rules_variant
        ):
            add(
                SolitaireAction(
                    "FOUNDATION_TO_TABLEAU",
                    source_col=suit_idx,
                    target_col=target_col,
                )
            )
    return candidates


def heuristic_rollout_policy(
    game: Game,
    state: SolitaireState,
    rng: random.Random,
) -> Any:
    actions = priority_actions(state, game)
    if not actions:
        return None
    return rng.choice(actions)
