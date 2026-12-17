"""Wire fields produced by the view adapters, before JSON stringifies numeric keys."""

from typing import Any, Literal, TypedDict


class View(TypedDict):
    current_player: int
    viewer_pid: int


class CheckersData(View):
    type: Literal["checkers"]
    board: list[list[int]]
    ply_count: int
    non_progress_plies: int


class FourInARowData(View):
    type: Literal["four_in_a_row"]
    turn: int
    rows: int
    cols: int
    connect: int
    grid: list[list[int]]
    winner: int | None
    is_draw: bool
    is_game_over: bool


class SchottenTottenData(View):
    type: Literal["schotten_totten"]
    turn: int
    opponent_pid: int
    deck_size: int
    hand_size: int
    frontiers: list[dict[str, Any]]
    hand: list[dict[str, Any]]
    opponent_hand_size: int
    claim_pending: bool
    draw_pending: bool
    winner: int | None
    claimed_counts: dict[int, int]


class KingdominoData(View):
    type: Literal["kingdomino"]
    turn: int
    phase: str
    num_players: int
    draft_size: int
    pick_order: list[int]
    tile_stack_size: int
    boards: dict[str, Any]
    draft: list[dict[str, Any]]
    placement_queue: list[dict[str, Any]]
    placement_idx: int
    current_tile: dict[str, Any] | None
    valid_placements: list[dict[str, Any]]
    scores: dict[int, int]
    winner: int | None
    is_game_over: bool


class OdinData(View):
    type: Literal["odin"]
    turn: int
    round: int
    phase: str
    num_players: int
    point_limit: int
    scores: list[int]
    hands: list[dict[str, Any]]
    table: list[dict[str, Any]]
    table_value: int
    table_size: int
    consecutive_passes: int
    last_player: int | None
    pending_old_cards: list[dict[str, Any]]
    discard_size: int
    winner: int | None
    is_game_over: bool


class SolitaireData(View):
    type: Literal["solitaire"]
    rules_variant: str
    turn: int
    stock_size: int
    waste: list[dict[str, Any]]
    waste_top: dict[str, Any] | None
    foundations: dict[str, dict[str, Any]]
    tableau: list[list[dict[str, Any]]]
    foundation_count: int
    face_down_count: int
    lost_reason: str | None
    is_game_over: bool
    is_won: bool


RenderData = (
    CheckersData | FourInARowData | SchottenTottenData | KingdominoData | OdinData | SolitaireData
)
