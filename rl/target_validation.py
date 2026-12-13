"""Shared supervised-target validation; unknown legacy value provenance is explicit."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rl.search_data import SearchDataExample


def validate_example(example: SearchDataExample) -> None:
    prefix = f"{example.game} turn {example.turn}"

    def fail(field: str) -> None:
        raise ValueError(f"{prefix}: invalid {field}")

    key = example.game.casefold().replace(" ", "_")
    expected = {
        "4_in_a_row": (7, (126, 130)),
        "four_in_a_row": (7, (126, 130)),
        "schotten_totten": (496, (1082,)),
    }.get(key)
    if expected and (
        len(example.legal_mask) != expected[0] or len(example.observation) not in expected[1]
    ):
        fail("observation/mask shape")
    if not example.observation or any(not math.isfinite(float(x)) for x in example.observation):
        fail("observation")
    if (
        not example.legal_mask
        or any(x not in (0, 1) for x in example.legal_mask)
        or not any(example.legal_mask)
    ):
        fail("legal_mask")
    if len(example.policy_target) != len(example.legal_mask):
        fail("policy shape")
    if any(not math.isfinite(float(p)) or p < 0 for p in example.policy_target):
        fail("policy finite/nonnegative")
    if abs(sum(example.policy_target) - 1.0) > 1e-5:
        fail("policy normalization")
    if any(
        p > 0 and not mask
        for p, mask in zip(example.policy_target, example.legal_mask, strict=True)
    ):
        fail("illegal policy mass")
    if key in {"4_in_a_row", "four_in_a_row"}:
        from games.four_in_a_row.state import FourInARowState

        obs = example.observation
        if len(obs) == 130 and obs[126] != 1:
            fail("actor perspective")
        grid = [[0] * 7 for _ in range(6)]
        for col in range(7):
            occupied = False
            for row in range(6):
                idx = (7 * row + col) * 3
                mine, other = obs[idx + 1 : idx + 3]
                if mine not in (0, 1) or other not in (0, 1) or mine + other > 1:
                    fail("board channels")
                if occupied and not (mine or other):
                    fail("board gravity")
                occupied = bool(mine or other)
                grid[row][col] = int(mine + 2 * other)
        state = FourInARowState(grid=grid, rows=6, cols=7, connect=4, current=0)
        if any(state._mask_has_win(state.player_mask(pid)) for pid in (0, 1)) or (
            len(obs) == 130 and obs[127]
        ):
            fail("terminal board")
        if list(example.legal_mask) != [int(cell == 0) for cell in grid[0]]:
            fail("board legal_mask")
    if not math.isfinite(example.value_target) or not -1 <= example.value_target <= 1:
        fail("value_target [-1,1]")
    if not math.isfinite(example.sample_weight) or not 0 < example.sample_weight <= 1000:
        fail("sample_weight (0,1000]")
    if example.player_id not in (0, 1) and expected:
        fail("player perspective")
    source = example.metadata.get("value_source")
    if source is not None:
        if source not in {"terminal", "search_bootstrap"}:
            fail("value provenance")
        if example.metadata.get("value_perspective") != "root_player_utility":
            fail("value perspective")
        if source == "terminal" and (
            not example.metadata.get("terminal_reason")
            or (expected and example.metadata["terminal_reason"] != "terminal")
            or example.metadata["terminal_reason"]
            in {
                "max_turns_exceeded",
                "max_game_length",
                "runner_failure",
                "external_cutoff",
                "forfeit",
            }
        ):
            fail("terminal value provenance")
    if example.action_values is not None and (
        len(example.action_values) != len(example.legal_mask)
        or any(
            v is not None and (not math.isfinite(v) or not -1 <= v <= 1)
            for v in example.action_values
        )
    ):
        fail("action_values")
