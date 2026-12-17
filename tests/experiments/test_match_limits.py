from __future__ import annotations

import logging

from agents.defaults import create_agent
from experiments.match_runner import run_match
from games.solitaire.game import (
    SolitaireGame,
)


def test_run_match_can_suppress_lenient_max_turn_warning(caplog):
    game = SolitaireGame(seed=1)
    agent = create_agent("heuristic", game=game)
    caplog.set_level(logging.WARNING)

    result = run_match(
        game,
        [agent],
        strict=False,
        max_turns=0,
        log_aborts=False,
    )

    assert not result.terminated_cleanly
    assert result.abort_reason == "max_turns_exceeded"
    assert not any("hit max_turns" in record.message for record in caplog.records)
