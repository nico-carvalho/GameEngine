"""Complete move generation, early-exit availability and direct validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from games.solitaire.cards import SUITS, Card
from games.solitaire.state import (
    NUM_TABLEAU_COLUMNS,
    SolitaireAction,
    SolitaireState,
    _card_can_move_to_foundation,
)

if TYPE_CHECKING:
    from games.solitaire.game import SolitaireGame
from games.solitaire.placement import _tableau_targets_for_card


def _legal_actions_no_terminal_check(
    game: SolitaireGame,
    state: SolitaireState,
) -> list[SolitaireAction]:
    actions: list[SolitaireAction] = []
    tableau_targets, empty_targets, target_index = game._tableau_target_context(state)
    sequence_starts = [game._valid_tableau_sequence_starts(col) for col in state.tableau]
    if state.stock:
        actions.append(SolitaireAction("DRAW_STOCK"))
    elif state.waste:
        actions.append(SolitaireAction("RESET_STOCK"))

    waste = state.top_waste()
    if waste is not None:
        if game._can_move_to_foundation(state, waste):
            actions.append(SolitaireAction("WASTE_TO_FOUNDATION"))
        for target_col in _tableau_targets_for_card(
            waste, empty_targets, target_index, state.rules_variant
        ):
            if target_col >= 0:
                actions.append(
                    SolitaireAction(
                        "WASTE_TO_TABLEAU",
                        target_col=target_col,
                    )
                )

    for suit_idx, suit in enumerate(SUITS):
        if not state.foundations[suit]:
            continue
        card = state.foundations[suit][-1]
        for target_col in _tableau_targets_for_card(
            card, empty_targets, target_index, state.rules_variant
        ):
            actions.append(
                SolitaireAction(
                    "FOUNDATION_TO_TABLEAU",
                    source_col=suit_idx,
                    target_col=target_col,
                )
            )

    for source_col in range(NUM_TABLEAU_COLUMNS):
        col = state.tableau[source_col]
        if not col:
            continue
        top = col[-1]
        if top.face_up and game._can_move_to_foundation(state, top.card):
            actions.append(
                SolitaireAction(
                    "TABLEAU_TO_FOUNDATION",
                    source_col=source_col,
                )
            )

        for start_idx in sequence_starts[source_col]:
            count = len(col) - start_idx
            moving_card = col[start_idx].card
            for target_col in _tableau_targets_for_card(
                moving_card, empty_targets, target_index, state.rules_variant
            ):
                if target_col == source_col:
                    continue
                actions.append(
                    SolitaireAction(
                        "TABLEAU_TO_TABLEAU",
                        source_col=source_col,
                        target_col=target_col,
                        count=count,
                    )
                )
    return actions


def _has_legal_actions_no_terminal_check(game: SolitaireGame, state: SolitaireState) -> bool:
    if state.stock or state.waste:
        return True

    tableau_targets, empty_targets, target_index = game._tableau_target_context(state)
    for pile in state.foundations.values():
        if pile and _tableau_targets_for_card(
            pile[-1], empty_targets, target_index, state.rules_variant
        ):
            return True

    for source_col, col in enumerate(state.tableau):
        if not col:
            continue
        top = col[-1]
        if top.face_up and game._can_move_to_foundation(state, top.card):
            return True
        for start_idx in game._valid_tableau_sequence_starts(col):
            moving_card = col[start_idx].card
            for target_col in _tableau_targets_for_card(
                moving_card, empty_targets, target_index, state.rules_variant
            ):
                if target_col != source_col:
                    return True
    return False


def _is_legal_action(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
) -> bool:
    game._require_variant(state)
    if state.is_won or state.is_lost or state.turn >= game.max_game_length:
        return False
    if action.kind == "DRAW_STOCK":
        return bool(state.stock)
    if action.kind == "RESET_STOCK":
        return not state.stock and bool(state.waste)
    if action.kind == "WASTE_TO_FOUNDATION":
        waste = state.top_waste()
        return waste is not None and game._can_move_to_foundation(state, waste)
    if action.kind == "WASTE_TO_TABLEAU":
        waste = state.top_waste()
        return (
            waste is not None
            and 0 <= action.target_col < NUM_TABLEAU_COLUMNS
            and game._can_place_on_tableau(state, waste, action.target_col)
        )
    if action.kind == "TABLEAU_TO_FOUNDATION":
        if not 0 <= action.source_col < NUM_TABLEAU_COLUMNS:
            return False
        source = state.tableau[action.source_col]
        if not source or not source[-1].face_up:
            return False
        return game._can_move_to_foundation(state, source[-1].card)
    if action.kind == "FOUNDATION_TO_TABLEAU":
        if not 0 <= action.source_col < len(SUITS):
            return False
        if not 0 <= action.target_col < NUM_TABLEAU_COLUMNS:
            return False
        pile = state.foundations[SUITS[action.source_col]]
        return bool(pile) and game._can_place_on_tableau(
            state,
            pile[-1],
            action.target_col,
        )
    if action.kind == "TABLEAU_TO_TABLEAU":
        if not 0 <= action.source_col < NUM_TABLEAU_COLUMNS:
            return False
        if not 0 <= action.target_col < NUM_TABLEAU_COLUMNS:
            return False
        if action.source_col == action.target_col or action.count <= 0:
            return False
        source = state.tableau[action.source_col]
        if action.count > len(source):
            return False
        start_idx = len(source) - action.count
        if start_idx not in game._valid_tableau_sequence_starts(source):
            return False
        return game._can_place_on_tableau(
            state,
            source[start_idx].card,
            action.target_col,
        )
    return False


def _can_move_to_foundation(game: SolitaireGame, state: SolitaireState, card: Card) -> bool:
    return _card_can_move_to_foundation(state, card)


def _can_place_on_tableau(
    game: SolitaireGame,
    state: SolitaireState,
    card: Card,
    target_col: int,
) -> bool:
    target = state.tableau[target_col]
    if not target:
        return game._can_place_on_tableau_target(card, None, game.rules_variant)
    top = target[-1]
    if not top.face_up:
        return False
    return game._can_place_on_tableau_target(card, top.card, game.rules_variant)
