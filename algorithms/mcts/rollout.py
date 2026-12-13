"""Rollout / simulation phase of MCTS.

Extracted from ``algorithms/mcts/search.py`` (docs/archive/REFACTOR.md M-C). The
rollout loop is by far the hottest code path in MCTS (called once per
iteration, then drills down to a terminal state), so giving it its own
module makes it easy to profile, benchmark and swap.

The public entry point is :func:`rollout`, which takes an immutable
:class:`RolloutConfig` and returns per-player rewards. Splitting the
config from the function keeps the call-site cheap — ``MCTSSearch``
builds one ``RolloutConfig`` per search call, not per iteration.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from algorithms.constants import heuristic_to_reward
from engine.action_policy import ActionPolicyMode, select_actions
from engine.game import Game


@dataclass(frozen=True)
class RolloutConfig:
    """Immutable rollout configuration.

    Grouping the rollout knobs into one config object means
    :func:`rollout` has a stable 3-arg signature
    (``game``, ``state``, ``cfg``). Previously the rollout method on
    ``MCTSSearch`` reached into ``self`` for five different attributes
    (``rng``, ``rollout_policy``, ``max_rollout_depth``,
    ``rollout_truncation_depth``, plus helpers) — fine when it was a
    method but noisy once promoted to a module-level function.

    Attributes:
        rng: Shared RNG. Reusing the caller's RNG ensures reproducible
            seeded searches across the whole MCTSSearch lifetime.
        rollout_policy: Explicit ``(game, state, rng) -> action`` policy
            set by the caller (e.g. GA-tuned heuristic rollouts). Takes
            precedence over the game's default policy.
        max_rollout_depth: Hard safety cap. Prevents infinite loops in
            games that might deadlock (none currently do, but cheap
            insurance).
        rollout_truncation_depth: Early-stop depth. Without a value function,
            ``0`` means play to terminal; with a value function, an explicit
            ``0`` means evaluate the current rollout leaf immediately. ``>0``
            cuts after that many rollout plies. ``-1`` adopts the per-game
            recommendation resolved at search time.
    """

    rng: random.Random
    rollout_policy: Callable[[Game, Any, random.Random], Any] | None
    max_rollout_depth: int
    rollout_truncation_depth: int
    value_fn: Callable[[Game, Any], dict[int, float]] | None = None
    action_policy_mode: str = ActionPolicyMode.RULES
    use_game_rollout_policy: bool = True
    stats: RolloutStats | None = None


@dataclass
class RolloutStats:
    """Aggregated counters for a batch of MCTS rollouts."""

    rollouts: int = 0
    depth_total: int = 0
    depth_max: int = 0
    chance_samples: int = 0
    terminal_rollouts: int = 0
    truncated_rollouts: int = 0
    safety_cap_rollouts: int = 0
    extended_rollouts: int = 0
    extension_plies: int = 0

    @property
    def avg_depth(self) -> float:
        return self.depth_total / self.rollouts if self.rollouts else 0.0

    @property
    def terminal_rate(self) -> float:
        return self.terminal_rollouts / self.rollouts if self.rollouts else 0.0

    @property
    def truncation_rate(self) -> float:
        return self.truncated_rollouts / self.rollouts if self.rollouts else 0.0


def rollout(game: Game, state: Any, cfg: RolloutConfig) -> dict[int, float]:
    """Simulate a random playout from the current state.

    Every hook used here is first-class on the ``Game`` ABC with a safe
    default, so the rollout loop no longer probes with ``getattr`` /
    ``hasattr``:

    * ``legal_actions_rollout`` — defaults to ``legal_actions``.
    * ``default_rollout_policy`` — defaults to ``None`` (uniform random).
    * ``recommended_mcts_truncation`` — defaults to ``0`` (play to terminal).

    Action selection precedence:
        1. Explicit ``cfg.rollout_policy`` (from the caller).
        2. ``game.default_rollout_policy()`` (per-game heuristic).
        3. Uniform-random over ``legal_actions_rollout``.
    """
    rng = cfg.rng
    stats = cfg.stats
    if stats is not None:
        stats.rollouts += 1
    legal_fn = game.legal_actions_rollout
    policy = cfg.rollout_policy
    if policy is None and cfg.use_game_rollout_policy:
        policy = game.default_rollout_policy()

    # Per-agent setting overrides per-game recommendation; -1 sentinel
    # means "use whatever the game recommends (default 0 = no truncation)".
    requested_trunc = cfg.rollout_truncation_depth
    trunc = requested_trunc
    if trunc < 0:
        trunc = game.recommended_mcts_truncation()

    depth = 0
    truncation_limit = trunc
    extension_resolved = False
    if game.is_terminal(state):
        if stats is not None:
            stats.depth_total += depth
            stats.depth_max = max(stats.depth_max, depth)
            stats.terminal_rollouts += 1
        return game.rewards(state)

    if cfg.value_fn is not None and requested_trunc == 0 and trunc == 0:
        if stats is not None:
            stats.depth_total += depth
            stats.depth_max = max(stats.depth_max, depth)
            stats.truncated_rollouts += 1
        return cfg.value_fn(game, state)

    while not game.is_terminal(state) and depth < cfg.max_rollout_depth:
        if trunc > 0 and depth >= truncation_limit:
            if not extension_resolved:
                extension = max(0, int(game.mcts_rollout_extension(state, trunc)))
                truncation_limit = trunc + extension
                extension_resolved = True
                if extension > 0 and stats is not None:
                    stats.extended_rollouts += 1
                    stats.extension_plies += extension
                if depth < truncation_limit:
                    continue
            if stats is not None:
                stats.depth_total += depth
                stats.depth_max = max(stats.depth_max, depth)
                stats.truncated_rollouts += 1
            # Truncated rollout: return heuristic-derived rewards
            # instead of continuing to a terminal. ``heuristic_to_reward``
            # remaps the [-1, 1] heuristic range to the [0, 1] win/draw/loss
            # range used by ``game.rewards()`` and UCB1 backups.
            if cfg.value_fn is not None:
                return cfg.value_fn(game, state)
            rewards = game.search_leaf_rewards(state)
            if rewards is not None:
                return rewards
            return {
                p: heuristic_to_reward(game.heuristic_fast(state, p))
                for p in range(game.num_players)
            }
        if game.is_chance_node(state):
            if stats is not None:
                stats.chance_samples += 1
            action = game.sample_chance_action(state, rng)
        else:
            if policy is not None:
                action = policy(game, state, rng)
                if action is not None:
                    game.apply_action_no_undo(state, action)
                    depth += 1
                    continue
            actions = legal_fn(state)
            if not actions:
                break
            actions = select_actions(
                game,
                state,
                legal_actions=actions,
                mode=cfg.action_policy_mode,
            ).actions
            if not actions:
                break
            action = rng.choice(actions)
        game.apply_action_no_undo(state, action)
        depth += 1

    if game.is_terminal(state):
        if stats is not None:
            stats.depth_total += depth
            stats.depth_max = max(stats.depth_max, depth)
            stats.terminal_rollouts += 1
        return game.rewards(state)
    if stats is not None:
        stats.depth_total += depth
        stats.depth_max = max(stats.depth_max, depth)
        stats.safety_cap_rollouts += 1
    return {p: 0.5 for p in range(game.num_players)}
