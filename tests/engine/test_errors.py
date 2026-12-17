"""Exception hierarchy + Environment strict-mode behaviour (docs/archive/REFACTOR.md §10.3).

These tests pin the contract that (a) every framework error is catchable
as :class:`engine.errors.GameEngineError` and (b) ``Environment`` raises
the right subclass in ``strict=True`` mode while still supporting the
web shell's lenient behaviour in ``strict=False``.
"""

from __future__ import annotations

from multiprocessing.reduction import ForkingPickler
from typing import Any

import pytest

from agents.base import Agent
from agents.random_agent import RandomAgent
from engine.environment import Environment
from engine.errors import (
    AgentTimeoutError,
    GameEngineError,
    IllegalActionError,
    MaxTurnsExceeded,
    ReproducibilityError,
    UnknownAgentError,
    UnknownGameError,
)
from engine.game import Game
from games.registry import get_game_spec, make_game


@pytest.mark.parametrize(
    "error",
    [
        IllegalActionError(1, None, [1, 2, 3], "Test"),
        MaxTurnsExceeded("Test", 4),
        AgentTimeoutError(1, 0.025),
        UnknownGameError("missing", ["odin"]),
        UnknownAgentError("missing", ["random"]),
        ReproducibilityError("missing seed"),
    ],
)
def test_worker_errors_round_trip(error: GameEngineError) -> None:
    restored = ForkingPickler.loads(ForkingPickler.dumps(error))
    assert type(restored) is type(error)
    assert restored.args == error.args
    assert vars(restored) == vars(error)


# ---------------------------------------------------------------------------
# Typed errors on registry lookups
# ---------------------------------------------------------------------------


def test_unknown_game_key_raises_UnknownGameError() -> None:
    with pytest.raises(UnknownGameError) as excinfo:
        get_game_spec("this-is-not-a-game")
    assert "this-is-not-a-game" in str(excinfo.value)
    # Multiply-inherits from KeyError so legacy callers still work.
    assert isinstance(excinfo.value, KeyError)
    assert isinstance(excinfo.value, GameEngineError)


def test_unknown_agent_key_raises_UnknownAgentError() -> None:
    from agents.defaults import create_agent

    with pytest.raises(UnknownAgentError) as excinfo:
        create_agent("superintelligent-ai")
    assert "superintelligent-ai" in str(excinfo.value)
    assert isinstance(excinfo.value, KeyError)
    assert isinstance(excinfo.value, GameEngineError)


# ---------------------------------------------------------------------------
# Environment strict mode
# ---------------------------------------------------------------------------


class _CheatingAgent(Agent):
    """Agent that returns a provably-illegal action.

    Used to prove strict mode raises :class:`IllegalActionError` rather
    than silently returning zero rewards.
    """

    def __init__(self) -> None:
        super().__init__(label="Cheater")

    def select_action(self, game: Game, state: Any) -> Any:
        return "definitely-not-legal"


class _NoneAgent(Agent):
    def select_action(self, game: Game, state: Any) -> Any:
        return None


def test_illegal_action_strict_mode_raises() -> None:
    game = make_game("schotten_totten", seed=1)
    env = Environment(game, agents=[_CheatingAgent(), RandomAgent()], strict=True)
    with pytest.raises(IllegalActionError) as excinfo:
        env.run()
    assert excinfo.value.player_id == 0
    assert excinfo.value.action == "definitely-not-legal"
    assert isinstance(excinfo.value, GameEngineError)


def test_none_action_strict_mode_raises_illegal_action() -> None:
    game = make_game("schotten_totten", seed=1)
    env = Environment(game, agents=[_NoneAgent(), RandomAgent()], strict=True)
    with pytest.raises(IllegalActionError) as excinfo:
        env.run()
    assert excinfo.value.action is None


def test_illegal_action_lenient_mode_terminates_with_zero_rewards() -> None:
    game = make_game("schotten_totten", seed=1)
    env = Environment(game, agents=[_CheatingAgent(), RandomAgent()], strict=False)
    result = env.run()
    assert result.terminated_cleanly is False
    assert result.abort_reason is not None
    assert all(r == 0.0 for r in result.rewards.values())


def test_max_turns_exceeded_strict_raises() -> None:
    """``Environment(max_turns=0, strict=True)`` never even runs one move."""
    game = make_game("schotten_totten", seed=1)
    env = Environment(game, agents=[RandomAgent(), RandomAgent()], max_turns=0, strict=True)
    with pytest.raises(MaxTurnsExceeded):
        env.run()


def test_strict_reproducible_requires_seed_on_stochastic_game() -> None:
    """Session-6 invariant: strict_reproducible + STOCHASTIC + no seed → raise."""
    game = make_game("schotten_totten")  # STOCHASTIC
    with pytest.raises(ReproducibilityError):
        Environment(
            game,
            agents=[RandomAgent(), RandomAgent()],
            strict_reproducible=True,
            chance_seed=None,
        )


def test_strict_reproducible_allows_seed() -> None:
    game = make_game("schotten_totten", seed=1)
    env = Environment(
        game,
        agents=[RandomAgent(), RandomAgent()],
        strict_reproducible=True,
        chance_seed=42,
    )
    result = env.run()
    assert result.terminated_cleanly is True
