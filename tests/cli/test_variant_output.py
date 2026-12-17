"""Regression coverage from tests/test_evidence_outcomes.py at 11ff0c4."""

import sys

import pytest

from cli import play_game


@pytest.mark.parametrize("key", ["solitaire", "solitaire_legacy"])
def test_cli_identifies_variant_and_reason(monkeypatch, capsys, key):
    monkeypatch.setattr(sys, "argv", ["play", "--game", key, "--players", "random", "--seed", "1"])
    play_game.main()
    output = capsys.readouterr().out
    assert (
        f"Game key: {key}\n" in output
        and "Terminal reason:" in output
        and "Master seed: 1" in output
    )
