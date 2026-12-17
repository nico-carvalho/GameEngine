"""Regression coverage from tests/test_cleanup.py at 11ff0c4."""

from __future__ import annotations

import sys

from games.four_in_a_row.game import FourInARowGame


def test_cli_result_prints_with_windows_redirected_output_encoding(monkeypatch):
    import io

    from engine.environment import MatchResult
    from visualization.cli_renderer import CLIRenderer

    output = io.BytesIO()
    console = io.TextIOWrapper(output, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    CLIRenderer(FourInARowGame()).render_result(
        MatchResult(
            game_name="4 in a Row",
            num_turns=7,
            rewards={0: 1.0, 1: 0.0},
            agent_labels={0: "Random"},
        )
    )
    console.flush()
    assert b"[top reward]" in output.getvalue()
    assert b"Winner: P0" in output.getvalue()
