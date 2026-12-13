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
import time
from collections import Counter
from typing import Any, cast

from agents.base import Agent, SearchStats
from algorithms.search_result import ActionScore, SearchResult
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
        self._last_stats: SearchStats | None = None

    @property
    def handles_imperfect_information(self) -> bool:
        return True

    # ------------------------------------------------------------------
    # Contract
    # ------------------------------------------------------------------

    def select_action(self, game: Game, state: Any) -> Any:
        self._last_stats = None
        started = time.perf_counter()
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

        votes: Counter = Counter({action: 0 for action in true_legal})
        order: list = []  # preserve first-occurrence order for tie-break
        searches: list[SearchStats | None] = []
        worlds: list[dict[str, Any]] = []
        from agents.tree_search_agent import AlphaBetaAgent

        collapse = (
            game.determinization_is_unique(state, player_id)
            and type(self.inner) is AlphaBetaAgent
            and self.inner.evaluator is None
            and self.inner.move_ordering is None
            and self.inner.sampling is None
            and self.inner.time_limit_sec is None
            and not self.inner.iterative_deepening
        )
        cached_action = None
        for _ in range(self.num_worlds):
            world = game.sample_determinization(state, player_id, self._rng)
            root_game = (
                game
                if true_legal == selection.full_actions
                else cast(Game, _RootLegalActionsGame(game, true_legal, world))
            )
            world_started = time.perf_counter()
            reused = collapse and bool(worlds)
            if reused:
                action = cached_action
                stats = None
            else:
                action = self.inner.select_action(root_game, world)
                stats_method = getattr(self.inner, "last_search_stats", None)
                stats = stats_method() if stats_method is not None else None
                searches.append(stats)
                cached_action = action
            worlds.append(
                {
                    "action": action if action in true_legal else None,
                    "reused": reused,
                    "elapsed_sec": time.perf_counter() - world_started,
                    "timed_out": stats.extra.get("timed_out") if stats else None,
                }
            )
            if action is None or action not in true_legal:
                continue
            if votes[action] == 0:
                order.append(action)
            votes[action] += 1

        if not any(votes.values()):
            return self._finish(
                self._rng.choice(true_legal), votes, searches, worlds, started, self.num_worlds
            )

        # Majority vote with first-occurrence tie-break and legality filter.
        winner = max(order, key=votes.__getitem__)
        return self._finish(winner, votes, searches, worlds, started, self.num_worlds)

    def _finish(
        self,
        action: Any,
        votes: Counter,
        searches: list[SearchStats | None],
        worlds: list[dict[str, Any]],
        started: float,
        logical_worlds: int,
    ) -> Any:
        elapsed = time.perf_counter() - started
        measured = [stats for stats in searches if stats is not None]
        cutoff_status = [stats.extra.get("timed_out") if stats else None for stats in searches]
        iterations = sum(stats.iterations for stats in measured)
        nodes = sum(int(stats.extra.get("node_count") or 0) for stats in measured)
        result = SearchResult(
            chosen_action=action,
            action_scores={a: ActionScore(action=a, visits=count) for a, count in votes.items()},
            elapsed_sec=elapsed,
            node_count=nodes,
            simulation_count=iterations,
            metadata={"algo": "pimc", "policy_semantics": "world_votes", "pimc_version": 2},
        )
        self._last_stats = SearchStats(
            label=self.label,
            iterations=iterations,
            elapsed_sec=elapsed,
            principal_variation=[action],
            root_value=None,
            extra={
                "algo": "pimc",
                "pimc_version": 2,
                "chosen_action": action,
                "requested_worlds": self.num_worlds,
                "logical_worlds": logical_worlds,
                "physical_searches": len(searches),
                "node_count": nodes,
                "node_count_semantics": "sum_reported_counters",
                "node_count_missing": sum(
                    stats is None or stats.extra.get("node_count") is None for stats in searches
                ),
                "completed_depth": min(
                    (int(s.extra.get("completed_depth", 0)) for s in measured), default=0
                ),
                "tt_hits": sum(int(s.extra.get("tt_hits", 0)) for s in measured),
                "tt_stores": sum(int(s.extra.get("tt_stores", 0)) for s in measured),
                "stats_missing": len(searches) - len(measured),
                "timed_out": True
                if any(value is True for value in cutoff_status)
                else False
                if cutoff_status and all(value is False for value in cutoff_status)
                else None,
                "votes": [{"action": a, "count": count} for a, count in votes.items()],
                "worlds": worlds,
                "search_result": result,
            },
        )
        return action

    # ------------------------------------------------------------------
    # Pass-through lifecycle hooks (the inner agent is the "real" agent)
    # ------------------------------------------------------------------

    def notify_result(self, game: Game, state: Any, reward: float) -> None:
        self.inner.notify_result(game, state, reward)

    def reset(self) -> None:
        self.inner.reset()
        self._last_stats = None

    def last_search_stats(self) -> SearchStats | None:
        return self._last_stats


class _RootLegalActionsGame:
    """Apply explicit root restrictions to the root position, including after undo."""

    def __init__(self, game: Game, root_actions: list[Any], root: Any) -> None:
        self._game = game
        self._root_actions = list(root_actions)
        self._key = (
            game.tree_reuse_key if game.tree_reuse_key(root) is not None else game.serialize_state
        )
        self._root_key = self._key(root)

    def legal_actions(self, state: Any) -> list[Any]:
        if self._key(state) == self._root_key:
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
