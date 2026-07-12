"""
Parallel game execution for tournaments and benchmarking.

Uses multiprocessing to run independent games concurrently, following the
pattern from the original Kingdomino/Schotten Totten repositories.

All factory classes are picklable (required by Windows' spawn-based
multiprocessing). Avoid using lambdas or local functions as factories.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from typing import Any, Callable, Dict, List, Optional

from engine.environment import MatchResult
from engine.game import Game


class GameFactory:
    """Picklable factory that creates Game instances by name.

    Delegates to :mod:`games.registry`, which is the single source of truth
    for game construction. This class exists only because multiprocessing
    on Windows requires picklable callables — a bare ``make_game`` with
    closed-over kwargs wouldn't survive ``spawn``-based pickling.
    """

    def __init__(self, game_name: str, **kwargs: Any) -> None:
        self.game_name = game_name
        self.kwargs = kwargs

    def __call__(self, seed: Optional[int] = None) -> Game:
        from games.registry import get_game_spec

        spec = get_game_spec(self.game_name)
        kwargs = dict(self.kwargs)
        num_players = kwargs.pop("num_players", None)
        stored_seed = kwargs.pop("seed", None)
        game_seed = stored_seed if seed is None else seed
        return spec.instantiate(
            num_players=num_players,
            seed=game_seed,
            extra=kwargs or None,
        )


#: Lazy mapping from agent key to the concrete class. Declared at module
#: level (not as a closure) so ``AgentFactory`` instances pickle cleanly
#: on Windows's spawn-based multiprocessing.
_AGENT_CLASS_IMPORTERS: Dict[str, Callable[[], type]] = {
    "random": lambda: __import__("agents.random_agent", fromlist=["RandomAgent"]).RandomAgent,
    "heuristic": lambda: (
        __import__("agents.heuristic_agent", fromlist=["HeuristicAgent"]).HeuristicAgent
    ),
    "mcts": lambda: __import__("agents.mcts_agent", fromlist=["MCTSAgent"]).MCTSAgent,
    "is_puct": lambda: (
        __import__(
            "agents.is_puct_agent",
            fromlist=["InformationSetPUCTAgent"],
        ).InformationSetPUCTAgent
    ),
    "alphabeta": lambda: (
        __import__("agents.tree_search_agent", fromlist=["AlphaBetaAgent"]).AlphaBetaAgent
    ),
    "belief_alphabeta": lambda: (
        __import__(
            "agents.belief_alphabeta_agent",
            fromlist=["BeliefAlphaBetaAgent"],
        ).BeliefAlphaBetaAgent
    ),
    "minimax": lambda: (
        __import__("agents.tree_search_agent", fromlist=["AlphaBetaAgent"]).AlphaBetaAgent
    ),
}


class AgentFactory:
    """Picklable factory that creates Agent instances by name.

    Only used by :class:`ParallelGameRunner` where callers have already
    resolved the per-profile hyperparameters (MCTS iterations, AB depth)
    and need a factory that survives Windows's ``spawn`` pickling.
    For single-process construction, prefer :func:`agents.defaults.create_agent`.
    """

    def __init__(self, agent_type: str, **kwargs: Any) -> None:
        key = agent_type.lower()
        if key not in _AGENT_CLASS_IMPORTERS:
            raise ValueError(
                f"Unknown agent: {agent_type!r}. Valid: {sorted(_AGENT_CLASS_IMPORTERS.keys())}"
            )
        self.agent_type = key
        self.kwargs = kwargs

    def __call__(self, seed: Optional[int] = None) -> Any:
        agent_cls = _AGENT_CLASS_IMPORTERS[self.agent_type]()
        kwargs = dict(self.kwargs)
        if seed is not None and self.agent_type in {
            "random",
            "mcts",
            "is_puct",
            "belief_alphabeta",
        }:
            kwargs.setdefault("seed", seed)
        return agent_cls(**kwargs)


class GameTask:
    """Describes a single game to run in parallel. Fully picklable."""

    def __init__(
        self,
        game_factory: Callable[[], Game],
        agent_factories: List[Callable[[], Any]],
        agent_labels: List[str],
        max_turns: int = 10_000,
        pimc_worlds: int = 1,
        chance_seed: Optional[int] = 0,
        determinization_seed: Optional[int] = None,
        game_seed: Optional[int] = None,
        strict: bool = True,
        strict_reproducible: bool = True,
    ) -> None:
        self.game_factory = game_factory
        self.agent_factories = agent_factories
        self.agent_labels = agent_labels
        self.max_turns = max_turns
        #: Ensemble size for DeterminizationWrapper on imperfect-info games.
        #: ``1`` is the minimum that still prevents cheating; higher values
        #: improve decision quality at linear time cost.
        self.pimc_worlds = pimc_worlds
        self.chance_seed = chance_seed
        self.determinization_seed = determinization_seed
        self.game_seed = chance_seed if game_seed is None else game_seed
        self.strict = strict
        self.strict_reproducible = strict_reproducible


def _run_single_game(task: GameTask) -> MatchResult:
    """Top-level function for multiprocessing (must be picklable).

    Automatically wraps every non-human agent with a
    ``DeterminizationWrapper`` when the game is imperfect information,
    so tournaments and benchmarks enforce the same no-cheating policy
    as the web UI. See README § "Imperfect-Information Policy".
    """
    from experiments.match_runner import run_match

    if isinstance(task.game_factory, GameFactory):
        game = task.game_factory(seed=task.game_seed)
    else:
        game = task.game_factory()
    raw_agents = []
    for seat, factory in enumerate(task.agent_factories):
        try:
            raw_agents.append(factory((task.game_seed or 0) + seat))
        except TypeError:
            raw_agents.append(factory())
    result = run_match(
        game,
        raw_agents,
        chance_seed=task.chance_seed,
        determinization_seed=task.determinization_seed,
        strict=task.strict,
        strict_reproducible=task.strict_reproducible,
        max_turns=task.max_turns,
        pimc_worlds=task.pimc_worlds,
    )
    result.agent_labels = {i: task.agent_labels[i] for i in range(len(raw_agents))}
    return result


class ParallelGameRunner:
    """Run multiple independent games across worker processes.

    Args:
        num_workers: Number of worker processes. Defaults to CPU count - 1.
        maxtasksperchild: Restart workers after this many tasks (memory hygiene).
    """

    def __init__(
        self,
        num_workers: Optional[int] = None,
        maxtasksperchild: int = 500,
    ) -> None:
        cpus = os.cpu_count() or 1
        self.num_workers = min(num_workers or max(1, cpus - 1), cpus)
        self.maxtasksperchild = maxtasksperchild

    def run_games(self, tasks: List[GameTask]) -> List[MatchResult]:
        """Execute all tasks in parallel and return results."""
        if not tasks:
            return []

        actual_workers = min(self.num_workers, len(tasks))
        if actual_workers <= 1:
            return [_run_single_game(t) for t in tasks]

        with mp.Pool(
            processes=actual_workers,
            maxtasksperchild=self.maxtasksperchild,
        ) as pool:
            results = pool.map(_run_single_game, tasks)

        return results

    def run_games_batched(
        self,
        tasks: List[GameTask],
        batch_size: int = 50,
        callback: Optional[Callable[[List[MatchResult]], None]] = None,
    ) -> List[MatchResult]:
        """Execute tasks in batches with optional progress callback."""
        all_results: List[MatchResult] = []

        for start in range(0, len(tasks), batch_size):
            batch = tasks[start : start + batch_size]
            results = self.run_games(batch)
            all_results.extend(results)
            if callback:
                callback(results)

        return all_results
