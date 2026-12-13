"""Reinforcement learning agent scaffold.

This agent uses a policy network to select actions. The actual network
architecture and training are handled by the rl module - this is just
the agent wrapper that integrates with the framework.

Supports the GDL-aligned interface:
    - observation_tensor(state, pid) for neural network input
    - legal_actions_mask(state) for masking illegal actions
    - action_to_int / int_to_action for encoding/decoding
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agents.base import Agent, SearchStats
from algorithms.search_metadata import search_metadata
from engine.action_policy import ActionPolicyMode, select_actions
from engine.game import Game


class RLAgent(Agent):
    """Agent that selects actions using a trained policy network.

    The policy_fn should accept (observation_tensor, legal_actions_mask) and
    return an action integer. Falls back to (game, state) signature for
    backward compatibility.

    Args:
        policy_fn: Callable(game, state) -> action, OR
                   Callable(tensor, mask) -> int  (when use_tensor=True).
        temperature: Sampling temperature (0 = greedy, >0 = stochastic).
        use_tensor: If True, pass observation_tensor + mask to policy_fn.
    """

    def __init__(
        self,
        policy_fn: Callable | None = None,
        state_encoder: Callable | None = None,
        temperature: float = 0.0,
        use_tensor: bool = False,
        label: str | None = None,
    ) -> None:
        super().__init__(label=label or "RL")
        self._policy_fn = policy_fn
        self._state_encoder = state_encoder
        self.temperature = temperature
        self.use_tensor = use_tensor
        self._transitions: list[Any] = []
        self._last_stats: SearchStats | None = None

    def select_action(self, game: Game, state: Any) -> Any:
        import time

        t0 = time.perf_counter()
        if self._policy_fn is None:
            import random as _rng

            actions = select_actions(game, state, mode=ActionPolicyMode.FILTERED).actions
            action = _rng.choice(actions) if actions else None
            self._record_stats(
                action,
                time.perf_counter() - t0,
                {"selector_mode": "random_fallback"},
            )
            return action

        if self.use_tensor:
            action = self._select_with_tensor(game, state)
            self._record_stats(
                action,
                time.perf_counter() - t0,
                {"selector_mode": "tensor_policy"},
            )
            return action

        action = self._policy_fn(game, state)
        self._record_stats(
            action,
            time.perf_counter() - t0,
            {"selector_mode": "state_policy"},
        )
        return action

    def _select_with_tensor(self, game: Game, state: Any) -> Any:
        """Use observation_tensor + legal_actions_mask for action selection."""
        assert self._policy_fn is not None
        pid = game.current_player(state)
        tensor = game.observation_tensor(state, pid)
        mask = game.legal_actions_mask(state)
        action_int = self._policy_fn(tensor, mask)
        action = game.int_to_action(state, action_int)
        if action is not None:
            return action
        actions = select_actions(game, state, mode=ActionPolicyMode.FILTERED).actions
        if actions:
            import random as _rng

            return _rng.choice(actions)
        return None

    def notify_result(self, game: Game, state: Any, reward: float) -> None:
        """Store the final reward for learning."""
        self._transitions.append({"reward": reward})

    def reset(self) -> None:
        self._transitions.clear()
        self._last_stats = None

    def last_search_stats(self) -> SearchStats | None:
        return self._last_stats

    def _record_stats(
        self,
        action: Any,
        elapsed: float,
        extra: dict[str, Any],
    ) -> None:
        self._last_stats = SearchStats(
            label=self.label,
            iterations=0,
            elapsed_sec=elapsed,
            principal_variation=[action] if action is not None else [],
            root_value=None,
            extra={
                **search_metadata(
                    algo="rl",
                    forced_action=False,
                    single_legal_action=None,
                    **extra,
                ),
                "tactical_guard": False,
            },
        )


class TacticalGuardedRLAgent(Agent):
    """Hybrid RL policy guarded by the game's public tactical hook.

    This is intentionally not a pure RL policy. It is useful as a
    diagnostic/safety wrapper, but pure RL training and promotion gates
    should evaluate :class:`RLAgent` directly.
    """

    def __init__(self, inner: RLAgent, label: str | None = None) -> None:
        super().__init__(label=label or f"{inner.label} + Forced")
        self.inner = inner
        self._last_stats: SearchStats | None = None

    def select_action(self, game: Game, state: Any) -> Any:
        import time

        t0 = time.perf_counter()
        selection = select_actions(game, state, mode=ActionPolicyMode.GUARDED)
        legal = selection.actions
        forced = selection.forced_action
        if forced is not None:
            self._last_stats = SearchStats(
                label=self.label,
                iterations=0,
                elapsed_sec=time.perf_counter() - t0,
                principal_variation=[forced],
                root_value=None,
                extra={
                    **search_metadata(
                        algo="rl_tactical_guarded",
                        selector_mode="forced_action_guard",
                        forced_action=True,
                        single_legal_action=len(legal) == 1,
                        **selection.metadata,
                    ),
                    "tactical_guard": True,
                },
            )
            return forced
        action = self.inner.select_action(game, state)
        inner_stats = self.inner.last_search_stats()
        extra = {
            **search_metadata(
                algo="rl_tactical_guarded",
                selector_mode="inner_rl",
                forced_action=False,
                single_legal_action=len(legal) == 1,
            ),
            "tactical_guard": True,
        }
        if inner_stats is not None:
            extra.update(inner_stats.extra)
            extra["algo"] = "rl_tactical_guarded"
            extra["selector_mode"] = "inner_rl"
            extra["tactical_guard"] = True
            extra["forced_action"] = False
            extra["single_legal_action"] = len(legal) == 1
        self._last_stats = SearchStats(
            label=self.label,
            iterations=0,
            elapsed_sec=time.perf_counter() - t0,
            principal_variation=[action] if action is not None else [],
            root_value=inner_stats.root_value if inner_stats is not None else None,
            extra=extra,
        )
        return action

    def notify_result(self, game: Game, state: Any, reward: float) -> None:
        self.inner.notify_result(game, state, reward)

    def reset(self) -> None:
        self.inner.reset()
        self._last_stats = None

    def last_search_stats(self) -> SearchStats | None:
        return self._last_stats


# Backward-compatible import alias for old tests/artifacts. New code should use
# TacticalGuardedRLAgent and the rl_tactical_guarded model key.
ForcedActionRLAgent = TacticalGuardedRLAgent
