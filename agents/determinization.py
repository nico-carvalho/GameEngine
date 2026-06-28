"""Determinization wrapper for imperfect-information games.

Wraps any existing ``Agent`` so that, on each ``select_action`` call, the
inner agent is run on *K* randomly sampled determinizations of the true
state rather than the true state itself. This implements Perfect-
Information Monte Carlo (PIMC) and is the mechanism that prevents
framework agents from cheating on games declared
``GameType.IMPERFECT_INFORMATION`` (Schotten Totten, Odin).

Aggregation
-----------
Currently implements **majority-vote** aggregation: the action picked
most often across the K worlds wins. Ties are broken by first
occurrence (stable across Python versions).

Future aggregation modes are documented in ``IMPROVE.md``:
  * Score-sum — requires inner agents to return per-action scores
    (extends the ``Agent`` contract with an optional
    ``select_action_scored`` method).
  * Root-parallel UCB merge — merges visit counts across K MCTS trees.
    This is best-quality for MCTS specifically and is the stepping
    stone to full ISMCTS (which would live next to ``MCTSSearch`` and
    reuse the per-game ``sample_determinization``).

Correctness contract
--------------------
The wrapper trusts that the inner agent's returned action is legal in
the determinized world it was given. After voting, the chosen action is
checked against the *real* state's ``legal_actions`` set; if the vote
winner turns out to be illegal in the true world (which can happen if a
game incorrectly exposes actions that depend on hidden state), the
wrapper falls back to the most-voted action that *is* legal.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

from agents.base import Agent
from engine.action_policy import ActionPolicyMode, select_actions
from engine.game import Game, GameType


class DeterminizationWrapper(Agent):
    """PIMC wrapper around an inner ``Agent``.

    Args:
        inner: The agent to run on each sampled world.
        num_worlds: K — number of determinizations to sample per move.
            Defaults to 20 for imperfect-information games. ``K=1``
            still fixes cheating (the inner agent sees a resampled
            hidden state, not the true one) and costs the same as the
            un-wrapped agent.
        seed: RNG seed for the sampler (independent from any inner RNG).
        label: Display label; defaults to ``PIMC(inner.label, K=<K>)``.
    """

    def __init__(
        self,
        inner: Agent,
        num_worlds: int = 20,
        seed: int | None = None,
        label: str | None = None,
        action_policy_mode: str = ActionPolicyMode.RULES,
    ) -> None:
        if num_worlds < 1:
            raise ValueError("num_worlds must be >= 1")
        super().__init__(label=label or f"PIMC({inner.label}, K={num_worlds})")
        self.inner = inner
        self.num_worlds = num_worlds
        self.action_policy_mode = action_policy_mode
        self._rng = random.Random(seed)

    @property
    def handles_imperfect_information(self) -> bool:
        return True

    # ------------------------------------------------------------------
    # Contract
    # ------------------------------------------------------------------

    def select_action(self, game: Game, state: Any) -> Any:
        player_id = game.current_player(state)
        selection = select_actions(
            game,
            state,
            player_id=player_id,
            mode=self.action_policy_mode,
        )
        true_legal = selection.actions
        if not true_legal:
            return None
        if len(true_legal) == 1:
            # Short-circuit: no decision to make, no reason to search.
            return true_legal[0]

        votes: Counter = Counter()
        order: list = []  # preserve first-occurrence order for tie-break
        for _ in range(self.num_worlds):
            world = game.sample_determinization(state, player_id, self._rng)
            root_game = _RootLegalActionsGame(game, true_legal)
            action = self.inner.select_action(root_game, world)
            if action is None:
                continue
            if action not in votes:
                order.append(action)
            votes[action] += 1

        if not votes:
            return self._rng.choice(true_legal)

        # Majority vote with first-occurrence tie-break and legality filter.
        best_count = max(votes.values())
        for action in order:
            if votes[action] == best_count and action in true_legal:
                return action
        # If no majority-vote winner is actually legal in the true
        # world (can happen when the inner agent relies on leaked info),
        # fall back to the most-voted legal action.
        for action in sorted(votes, key=lambda a: (-votes[a], order.index(a))):
            if action in true_legal:
                return action
        # Last resort — uniformly pick a legal action to keep play going.
        return self._rng.choice(true_legal)

    # ------------------------------------------------------------------
    # Pass-through lifecycle hooks (the inner agent is the "real" agent)
    # ------------------------------------------------------------------

    def notify_result(self, game: Game, state: Any, reward: float) -> None:
        self.inner.notify_result(game, state, reward)

    def reset(self) -> None:
        self.inner.reset()

    def last_search_stats(self):
        return self.inner.last_search_stats()


class _RootLegalActionsGame:
    """Delegate that restricts only the first legal-action read."""

    def __init__(self, game: Game, root_actions: list[Any]) -> None:
        self._game = game
        self._root_actions = list(root_actions)
        self._root_used = False

    def legal_actions(self, state: Any) -> list[Any]:
        if not self._root_used:
            self._root_used = True
            return list(self._root_actions)
        return self._game.legal_actions(state)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._game, name)


def wrap_if_imperfect(
    agent: Agent,
    game: Game,
    num_worlds: int = 20,
    seed: int | None = None,
) -> Agent:
    """Return ``agent`` wrapped in a ``DeterminizationWrapper`` when
    ``game`` is imperfect-information; otherwise return ``agent`` untouched.

    Use this helper at agent-construction sites (e.g. the web shell's
    ``GameSession``, the CLI ``play_game``) to enforce the
    no-cheating policy consistently across the codebase.
    """
    if GameType.IMPERFECT_INFORMATION in game.game_type and not agent.handles_imperfect_information:
        return DeterminizationWrapper(
            agent,
            num_worlds=num_worlds,
            seed=seed,
            action_policy_mode=getattr(agent, "action_policy_mode", ActionPolicyMode.RULES),
        )
    return agent
