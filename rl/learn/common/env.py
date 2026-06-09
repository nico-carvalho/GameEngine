"""Small RL environment wrapper around the existing 4-in-a-row game API."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from games.four_in_a_row.game import FourInARowGame
from games.four_in_a_row.state import FourInARowState
from rl.learn.common.encoding import canonical_state_key


@dataclass(frozen=True)
class StepResult:
    """Result returned by :meth:`FourInARowEnv.step`.

    Rewards are in ``[-1, 1]`` from the perspective of the player who took
    ``action``: win ``1``, draw ``0``, loss ``-1``. Non-terminal moves return
    ``0``.
    """

    action: int
    actor: int
    reward: float
    done: bool
    next_state_key: Any | None
    next_legal_actions: list[int]
    info: dict[str, Any] = field(default_factory=dict)


class FourInARowEnv:
    """Stateful 4IR environment for simple RL experiments.

    The wrapper keeps the existing mutable game/state contract intact while
    exposing the small methods tabular, linear, and DQN learners need.
    """

    def __init__(
        self,
        *,
        rows: int = 4,
        cols: int = 4,
        connect: int = 4,
        seed: int | None = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.connect = connect
        self.seed = seed
        self.rng = random.Random(seed)
        self.game = FourInARowGame(rows=rows, cols=cols, connect=connect, seed=seed)
        self.state = self.game.initial_state()

    @property
    def num_actions(self) -> int:
        return self.game.num_distinct_actions

    def reset(self) -> FourInARowState:
        self.state = self.game.initial_state()
        return self.state

    def clone_state(self) -> FourInARowState:
        return self.game.clone_state(self.state)

    def legal_actions(self, state: FourInARowState | None = None) -> list[int]:
        return self.game.legal_actions(state or self.state)

    def legal_mask(self, state: FourInARowState | None = None) -> list[int]:
        return self.game.legal_actions_mask(state or self.state)

    def current_player(self, state: FourInARowState | None = None) -> int:
        return self.game.current_player(state or self.state)

    def state_key(
        self,
        state: FourInARowState | None = None,
        *,
        player_id: int | None = None,
    ) -> tuple[Any, ...]:
        return canonical_state_key(state or self.state, player_id=player_id)

    def terminal_value(self, state: FourInARowState, player_id: int) -> float:
        """Return terminal value in ``[-1, 1]`` for ``player_id``."""

        if not self.game.is_terminal(state):
            return 0.0
        reward = self.game.rewards(state).get(player_id, 0.5)
        return max(-1.0, min(1.0, 2.0 * reward - 1.0))

    def step(self, action: int) -> StepResult:
        if action not in self.legal_actions():
            raise ValueError(f"Illegal 4IR action {action!r}")

        actor = self.current_player()
        self.game.apply_action(self.state, action)
        done = self.game.is_terminal(self.state)
        reward = self.terminal_value(self.state, actor) if done else 0.0
        next_actions = [] if done else self.legal_actions()
        next_key = None if done else self.state_key()
        return StepResult(
            action=action,
            actor=actor,
            reward=reward,
            done=done,
            next_state_key=next_key,
            next_legal_actions=next_actions,
            info={
                "winner": self.state.winner,
                "draw": self.state.is_draw,
            },
        )
