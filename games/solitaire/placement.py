"""Shared Klondike placement tests, indexed destinations and bounded sequence cache."""

from __future__ import annotations

from functools import lru_cache

from games.solitaire.cards import Card
from games.solitaire.state import (
    SolitaireState,
    TableauCard,
)

_BLOCKED_TABLEAU_TARGET = object()


def _tableau_targets(state: SolitaireState) -> list[Card | object | None]:
    targets: list[Card | object | None] = []
    for col in state.tableau:
        if not col:
            targets.append(None)
            continue
        top = col[-1]
        targets.append(top.card if top.face_up else _BLOCKED_TABLEAU_TARGET)
    return targets


def _tableau_target_context(
    state: SolitaireState,
) -> tuple[list[Card | object | None], list[int], dict[tuple[int, str], list[int]]]:
    targets = _tableau_targets(state)
    empty_targets: list[int] = []
    target_index: dict[tuple[int, str], list[int]] = {}
    for target_col, target in enumerate(targets):
        if target is None:
            empty_targets.append(target_col)
        elif target is not _BLOCKED_TABLEAU_TARGET:
            assert isinstance(target, Card)
            required_rank = target.rank - 1
            if required_rank >= 1:
                key = (required_rank, _opposite_color(target.color))
                target_index.setdefault(key, []).append(target_col)
    return targets, empty_targets, target_index


def _can_place_on_tableau_target(
    card: Card,
    target: Card | object | None,
    rules_variant: str = "classic_klondike",
) -> bool:
    if target is None:
        return _can_open_empty_column(card, rules_variant)
    if target is _BLOCKED_TABLEAU_TARGET:
        return False
    assert isinstance(target, Card)
    return target.rank == card.rank + 1 and target.color != card.color


def _valid_tableau_sequence_starts(col: list[TableauCard]) -> list[int]:
    return list(_valid_tableau_sequence_starts_cached(_tableau_sequence_key(col)))


def _tableau_targets_for_card(
    card: Card,
    empty_targets: list[int],
    target_index: dict[tuple[int, str], list[int]],
    rules_variant: str = "classic_klondike",
) -> list[int]:
    indexed = target_index.get((card.rank, card.color), [])
    if not _can_open_empty_column(card, rules_variant):
        return list(indexed)
    if not empty_targets:
        return list(indexed)
    if not indexed:
        return list(empty_targets)
    return [*empty_targets, *indexed]


def _can_open_empty_column(card: Card, rules_variant: str) -> bool:
    return rules_variant == "legacy_any_rank" or card.rank == 13


def _opposite_color(color: str) -> str:
    return "red" if color == "black" else "black"


def _tableau_sequence_key(col: list[TableauCard]) -> tuple[tuple[int, str, bool], ...]:
    return tuple((entry.card.rank, entry.card.color, entry.face_up) for entry in col)


@lru_cache(maxsize=8192)
def _valid_tableau_sequence_starts_cached(
    col_key: tuple[tuple[int, str, bool], ...],
) -> tuple[int, ...]:
    starts: list[int] = []
    for idx in range(len(col_key) - 1, -1, -1):
        rank, color, face_up = col_key[idx]
        if not face_up:
            break
        if idx < len(col_key) - 1:
            lower_rank, lower_color, _ = col_key[idx + 1]
            if rank != lower_rank + 1:
                break
            if color == lower_color:
                break
        starts.append(idx)
    starts.reverse()
    return tuple(starts)
