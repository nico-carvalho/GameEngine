"""Centralised agent factories and default hyperparameters.

Before this module existed, every CLI (``cli/play_game``, ``cli/run_tournament``,
``cli/benchmark_agents``, …), the web shell (``interface/registry``), and the
parallel game runner (``engine/parallel``) each maintained its own copy of the
same ``MCTSAgent(iterations=..., rollout_truncation_depth=-1, reuse_tree=True)``
/ ``AlphaBetaAgent(depth=default_alphabeta_depth(game))`` boilerplate. Any
tweak (e.g. raising the tournament MCTS budget) required editing five files;
the tournament MCTS agent had already drifted to 300 iterations while the
interactive agent used 500, and two sites had the obsolete ``rollout_depth``
kwarg.

This module exposes:

* :class:`AgentProfile` — a named bundle of defaults that captures *where*
  an agent is going to be used (``INTERACTIVE`` for the web UI / human-vs-AI
  CLI, ``TOURNAMENT`` for batch benchmarks, ``GA_OPPONENT`` for the genetic
  tuner's in-process sparring partner).
* :func:`make_mcts`, :func:`make_alphabeta`, :func:`make_random`,
  :func:`make_heuristic` — the single authoritative factories.
* :func:`create_agent` — the same switchboard every CLI used to redefine,
  now living in one place and driven by :class:`AgentProfile`.
* :data:`PIMC_WORLDS_BY_PROFILE` — per-profile K for the
  ``DeterminizationWrapper`` used on imperfect-info games.

Callers that need to customise a specific knob (e.g. the tuner wants a
100-iteration MCTS opponent) pass the corresponding profile or, for fully
custom cases, construct the agent directly. Nothing in this module is
magic — it's the single source of truth for "what do we mean by 'MCTS'
in a tournament".
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agents.base import Agent
from agents.belief_alphabeta_agent import BeliefAlphaBetaAgent
from agents.heuristic_agent import HeuristicAgent
from agents.is_puct_agent import InformationSetPUCTAgent
from agents.mcts_agent import MCTSAgent
from agents.model_catalog import model_keys
from agents.random_agent import RandomAgent
from agents.tree_search_agent import AlphaBetaAgent, default_alphabeta_depth
from algorithms.constants import FAST_SEARCH_TIME_LIMIT_SEC
from engine.action_policy import ActionPolicyMode
from engine.config_registry import ConfigRegistry
from engine.errors import UnknownAgentError
from engine.game import Game

# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentProfile:
    """Bundle of defaults for one usage context of the framework agents.

    Keeping these values together (instead of as free-floating ints
    sprinkled across CLIs) makes it obvious *why* the tournament MCTS
    does fewer iterations than the interactive one and makes
    experimenting with new profiles (e.g. a ``BENCHMARK_HEAVY`` with
    2 000 iterations) a one-line addition.
    """

    name: str
    mcts_iterations: int
    #: Number of determinization worlds used by
    #: ``DeterminizationWrapper`` on imperfect-info games. ``1`` is the
    #: minimum that still prevents cheating; higher values improve
    #: decision quality at linear cost.
    pimc_worlds: int
    alphabeta_time_limit_sec: float | None = None


INTERACTIVE: AgentProfile = AgentProfile(
    name="interactive",
    mcts_iterations=500,
    pimc_worlds=20,
)
"""Profile for human-facing play (web UI, CLI play_game).

Favours decision quality over throughput because the agent is making
one move at a time with a human waiting.
"""

TOURNAMENT: AgentProfile = AgentProfile(
    name="tournament",
    mcts_iterations=300,
    pimc_worlds=1,
)
"""Profile for batch tournaments and benchmarks.

Trades a small amount of decision quality for 3–20× more games
per unit wall time. K=1 is the minimum PIMC ensemble size that still
prevents hidden-info leakage (see README § *Imperfect-Information
Policy*).
"""

GA_OPPONENT: AgentProfile = AgentProfile(
    name="ga_opponent",
    mcts_iterations=100,
    pimc_worlds=1,
)
"""Profile for the genetic tuner's sparring partner.

The tuner evaluates thousands of configurations per generation; the
MCTS opponent only needs to be "strong enough to produce a meaningful
win-rate signal", not tournament strength. 100 iterations keeps each
fitness eval fast.
"""


ALL_PROFILES: dict[str, AgentProfile] = {
    INTERACTIVE.name: INTERACTIVE,
    TOURNAMENT.name: TOURNAMENT,
    GA_OPPONENT.name: GA_OPPONENT,
}


PIMC_WORLDS_BY_PROFILE: dict[str, int] = {p.name: p.pimc_worlds for p in ALL_PROFILES.values()}


# ---------------------------------------------------------------------------
# Per-agent factories
# ---------------------------------------------------------------------------


def make_random(
    label: str | None = None,
    *,
    seed: int | None = None,
    action_policy_mode: str = ActionPolicyMode.RULES,
) -> RandomAgent:
    return RandomAgent(
        seed=seed,
        label=label or "Random",
        action_policy_mode=action_policy_mode,
    )


def make_heuristic(
    game: Game | None = None,
    label: str | None = None,
    *,
    config_dir: str = "configs",
    action_policy_mode: str = ActionPolicyMode.GUARDED,
    weights: dict[str, float] | None = None,
) -> HeuristicAgent:
    """Construct the default heuristic agent.

    When a game-specific ``best_model.json`` exists, the default heuristic uses
    that promoted weight set. Direct construction without a game, or without a
    promoted best config, keeps the legacy code-default heuristic path.
    """
    if game is None:
        return HeuristicAgent(label=label or "Heuristic", action_policy_mode=action_policy_mode)
    weights = (
        weights if weights is not None else load_best_heuristic_weights(game, config_dir=config_dir)
    )
    evaluator = (
        _weighted_heuristic_evaluator(_game_config_key(game), weights)
        if weights is not None
        else None
    )
    if game.name == "Solitaire":
        from agents.solitaire_heuristic_agent import SolitaireHeuristicAgent

        return SolitaireHeuristicAgent(
            evaluator=evaluator,
            label=label or "Heuristic",
            action_policy_mode=action_policy_mode,
        )
    if weights is None:
        return HeuristicAgent(label=label or "Heuristic", action_policy_mode=action_policy_mode)
    return HeuristicAgent(
        evaluator=evaluator,
        label=label or "Heuristic",
        action_policy_mode=action_policy_mode,
    )


def _game_config_key(game: Game) -> str:
    by_name = {
        "4 in a Row": "four_in_a_row",
        "Schotten Totten": "schotten_totten",
        "Kingdomino": "kingdomino",
        "Odin": "odin",
        "Solitaire": "solitaire",
        "Checkers": "checkers",
    }
    key = by_name.get(game.name)
    if key is None:
        raise ValueError(f"No heuristic config key is registered for {game.name!r}")
    return key


def _weighted_heuristic_evaluator(game_key: str, weights: dict[str, float]) -> Callable[..., float]:
    def evaluator(game: Game, state: Any, player_id: int) -> float:
        if game_key == "four_in_a_row":
            from games.four_in_a_row.evaluation import evaluate as evaluate_four_in_a_row

            return evaluate_four_in_a_row(game, state, player_id, weights=weights)
        if game_key == "schotten_totten":
            from games.schotten_totten.evaluation import evaluate as evaluate_schotten_totten

            return evaluate_schotten_totten(game, state, player_id, weights=weights)
        if game_key == "kingdomino":
            from games.kingdomino.evaluation import evaluate as evaluate_kingdomino

            return evaluate_kingdomino(game, state, player_id, weights=weights)
        if game_key == "odin":
            from games.odin.evaluation import evaluate as evaluate_odin

            return evaluate_odin(state, player_id, weights=weights)
        if game_key == "solitaire":
            from games.solitaire.evaluation import evaluate as evaluate_solitaire

            return evaluate_solitaire(game, state, player_id, weights=weights)
        if game_key == "checkers":
            from games.checkers.evaluation import evaluate as evaluate_checkers

            return evaluate_checkers(game, state, player_id, weights=weights)
        raise ValueError(f"No weighted heuristic evaluator for {game_key!r}")

    evaluator._heuristic_game_key = game_key  # type: ignore[attr-defined]
    evaluator._heuristic_weights = weights  # type: ignore[attr-defined]
    evaluator.symmetry_invariant = game_key == "four_in_a_row"  # type: ignore[attr-defined]
    return evaluator


def make_weighted_heuristic(
    game: Game,
    weights: dict[str, float],
    label: str | None = None,
    *,
    action_policy_mode: str = ActionPolicyMode.RULES,
) -> HeuristicAgent:
    """Construct a heuristic agent from an explicit weight dictionary."""
    game_key = _game_config_key(game)
    normalized = {str(key): float(value) for key, value in weights.items()}
    return HeuristicAgent(
        evaluator=_weighted_heuristic_evaluator(game_key, normalized),
        label=label or "Weighted Heuristic",
        action_policy_mode=action_policy_mode,
    )


def _code_default_heuristic_weights(game_key: str) -> dict[str, float]:
    if game_key == "four_in_a_row":
        from games.four_in_a_row.evaluation import DEFAULT_WEIGHTS
    elif game_key == "schotten_totten":
        from games.schotten_totten.evaluation import DEFAULT_WEIGHTS
    elif game_key == "kingdomino":
        from games.kingdomino.evaluation import DEFAULT_WEIGHTS
    elif game_key == "odin":
        from games.odin.evaluation import DEFAULT_WEIGHTS
    elif game_key == "solitaire":
        from games.solitaire.evaluation import DEFAULT_WEIGHTS
    elif game_key == "checkers":
        from games.checkers.evaluation import DEFAULT_WEIGHTS
    else:
        raise ValueError(f"No default heuristic weights for {game_key!r}")
    return {str(key): float(value) for key, value in DEFAULT_WEIGHTS.items()}


def make_tuned_heuristic(
    game: Game | None,
    label: str | None = None,
    *,
    config_dir: str = "configs",
    action_policy_mode: str = ActionPolicyMode.GUARDED,
) -> HeuristicAgent:
    """Construct a heuristic agent from the preferred tuned config.

    ``best_model.json`` is preferred, then ``latest.json``, then code defaults.
    """
    if game is None:
        raise ValueError("heuristic_tuned requires a concrete game instance")
    game_key = _game_config_key(game)
    weights = load_tuned_heuristic_weights(game, config_dir=config_dir)
    return HeuristicAgent(
        evaluator=_weighted_heuristic_evaluator(game_key, weights),
        label=label or f"Tuned Heuristic ({game_key})",
        action_policy_mode=action_policy_mode,
    )


def _weight_registry_key(game: Game) -> str:
    if getattr(game, "rules_variant", None) == "legacy_any_rank":
        return "solitaire_legacy"
    return _game_config_key(game)


def load_tuned_heuristic_weights(
    game: Game | None,
    *,
    config_dir: str = "configs",
) -> dict[str, float]:
    """Load preferred heuristic weights for ``game`` with code-default fallback."""
    if game is None:
        raise ValueError("tuned heuristic weights require a concrete game instance")
    registry = ConfigRegistry(base_dir=config_dir)
    try:
        entry = registry.load_preferred(
            _weight_registry_key(game),
            "heuristic",
        )
    except FileNotFoundError:
        if config_dir != "configs":
            raise
        return _code_default_heuristic_weights(_game_config_key(game))
    return {str(key): float(value) for key, value in entry.params.items()}


def load_preferred_heuristic_weights(
    game: Game | None,
    *,
    config_dir: str = "configs",
) -> dict[str, float] | None:
    """Load promoted/latest weights for default heuristic agents if present."""
    if game is None:
        return None
    registry = ConfigRegistry(base_dir=config_dir)
    try:
        entry = registry.load_preferred(
            _weight_registry_key(game),
            "heuristic",
        )
    except FileNotFoundError:
        if config_dir != "configs":
            raise
        return None
    return {str(key): float(value) for key, value in entry.params.items()}


def load_best_heuristic_weights(
    game: Game | None,
    *,
    config_dir: str = "configs",
) -> dict[str, float] | None:
    """Load promoted best heuristic weights for default heuristic agents."""
    if game is None:
        return None
    registry = ConfigRegistry(base_dir=config_dir)
    try:
        entry = registry.load_best(
            _weight_registry_key(game),
            "heuristic",
        )
    except FileNotFoundError:
        if config_dir != "configs":
            raise
        return None
    return {str(key): float(value) for key, value in entry.params.items()}


def make_tuned_leaf_rewards(
    game: Game | None,
    *,
    config_dir: str = "configs",
) -> Callable[[Game, Any], dict[int, float]]:
    """Build an explicit config-backed leaf reward function for search.

    This intentionally does not alter ``game.heuristic``. Search profiles
    must opt in by passing the returned callable as a value function.
    """
    if game is None:
        raise ValueError("tuned leaf rewards require a concrete game instance")
    game_key = _game_config_key(game)
    weights = load_tuned_heuristic_weights(game, config_dir=config_dir)
    evaluator = _weighted_heuristic_evaluator(game_key, weights)

    def leaf_rewards(g: Game, state: Any) -> dict[int, float]:
        from algorithms.constants import heuristic_to_reward

        if g.is_terminal(state):
            return g.rewards(state)
        return {
            player_id: heuristic_to_reward(evaluator(g, state, player_id))
            for player_id in range(g.num_players)
        }

    return leaf_rewards


def make_mcts(
    profile: AgentProfile = INTERACTIVE,
    label: str | None = None,
    *,
    iterations: int | None = None,
    action_policy_mode: str = ActionPolicyMode.GUARDED,
    use_game_rollout_policy: bool = True,
    seed: int | None = None,
) -> MCTSAgent:
    """Construct an ``MCTSAgent`` with framework-standard defaults.

    ``rollout_truncation_depth=-1`` opts into the per-game
    ``recommended_mcts_truncation`` default (30 for Kingdomino / Odin,
    0 for Schotten Totten). ``reuse_tree=True`` is a no-op on games
    that don't define ``state_key`` and a speed-up on those that do
    (Kingdomino). Pass ``iterations`` to override the profile default.
    """
    return MCTSAgent(
        iterations=iterations if iterations is not None else profile.mcts_iterations,
        rollout_truncation_depth=-1,
        reuse_tree=True,
        label=label or "MCTS",
        action_policy_mode=action_policy_mode,
        use_game_rollout_policy=use_game_rollout_policy,
        seed=seed,
    )


def make_is_puct(
    profile: AgentProfile = INTERACTIVE,
    label: str | None = None,
    *,
    iterations: int | None = None,
    time_limit_sec: float | None = None,
    seed: int | None = None,
) -> InformationSetPUCTAgent:
    budget = iterations if iterations is not None else min(profile.mcts_iterations, 100)
    return InformationSetPUCTAgent(
        iterations=budget,
        time_limit_sec=time_limit_sec,
        rollout_truncation_depth=-1,
        label=label or "IS-PUCT",
        seed=seed,
    )


def make_mcts_trunc_8_fast(
    profile: AgentProfile = INTERACTIVE,
    label: str | None = None,
    *,
    iterations: int | None = None,
    time_limit_sec: float | None = None,
    seed: int | None = None,
) -> MCTSAgent:
    """Construct the single optimized MCTS variant exposed publicly."""
    return MCTSAgent(
        iterations=iterations if iterations is not None else profile.mcts_iterations,
        time_limit_sec=(FAST_SEARCH_TIME_LIMIT_SEC if time_limit_sec is None else time_limit_sec),
        rollout_truncation_depth=8,
        reuse_tree=True,
        adaptive_stopping=True,
        label=label or "Optimised MCTS (MCTS-Trunc-8)",
        seed=seed,
    )


def make_is_puct_fast(
    profile: AgentProfile = INTERACTIVE,
    label: str | None = None,
    *,
    iterations: int | None = None,
    time_limit_sec: float | None = None,
    seed: int | None = None,
) -> InformationSetPUCTAgent:
    """Construct the lower-budget, truncated optimized IS-PUCT variant."""
    budget = iterations if iterations is not None else min(profile.mcts_iterations, 50)
    return InformationSetPUCTAgent(
        iterations=budget,
        time_limit_sec=(FAST_SEARCH_TIME_LIMIT_SEC if time_limit_sec is None else time_limit_sec),
        rollout_truncation_depth=8,
        adaptive_stopping=True,
        label=label or "Optimised IS-PUCT (IS-PUCT-Fast)",
        seed=seed,
    )


def make_alphabeta(
    game: Game | None = None,
    label: str | None = None,
    *,
    depth: int | None = None,
    time_limit_sec: float | None = None,
    profile: AgentProfile = INTERACTIVE,
    action_policy_mode: str = ActionPolicyMode.RULES,
) -> AlphaBetaAgent:
    """Construct an ``AlphaBetaAgent`` at the per-game recommended depth.

    ``game`` may be a ``Game`` instance or left as ``None`` to fall
    back to ``ALPHABETA_DEFAULT_DEPTH``. Pass ``depth`` to override.
    """
    budget = time_limit_sec
    if budget is None:
        budget = profile.alphabeta_time_limit_sec
    return AlphaBetaAgent(
        depth=depth if depth is not None else default_alphabeta_depth(game),
        time_limit_sec=budget,
        iterative_deepening=budget is not None,
        use_transposition_table=True,
        label=label or "AlphaBeta",
        action_policy_mode=action_policy_mode,
    )


def make_belief_alphabeta(
    game: Game | None = None,
    label: str | None = None,
    *,
    depth: int | None = None,
    num_worlds: int = 8,
    risk_lambda: float = 0.25,
    seed: int | None = None,
) -> BeliefAlphaBetaAgent:
    return BeliefAlphaBetaAgent(
        depth=depth if depth is not None else default_alphabeta_depth(game),
        num_worlds=num_worlds,
        risk_lambda=risk_lambda,
        label=label or "BeliefAlphaBeta",
        seed=seed,
    )


def make_rl(
    game: Game | None = None,
    label: str | None = None,
    *,
    checkpoint_dir: str = "checkpoints",
    tactical_guard: bool = False,
) -> Agent:
    """Construct a tensor-backed RL agent for games with trained policies."""
    from pathlib import Path

    from agents.rl_agent import RLAgent, TacticalGuardedRLAgent
    from rl.four_in_a_row_cnn import load_four_in_a_row_state_policy_fn

    if game is None or game.name != "4 in a Row":
        raise ValueError("The RL agent is currently implemented for 4 in a Row only")

    checkpoint_path = Path(checkpoint_dir)
    load_kwargs: dict[str, Any]
    if checkpoint_path.suffix == ".pt":
        load_kwargs = {"checkpoint_path": checkpoint_path}
    else:
        load_kwargs = {"checkpoint_dir": checkpoint_dir}

    agent = RLAgent(
        policy_fn=load_four_in_a_row_state_policy_fn(**load_kwargs),
        use_tensor=False,
        label=label or "RL",
    )
    if tactical_guard:
        return TacticalGuardedRLAgent(agent, label=label or "RL Tactical Guarded")
    return agent


# ---------------------------------------------------------------------------
# Switchboard
# ---------------------------------------------------------------------------


#: Canonical agent keys accepted by :func:`create_agent` and the CLIs.
VALID_AGENT_KEYS = model_keys(category="framework")


#: Factory signature: ``(profile, game, label, seed) -> Agent``.
_AgentBuilder = Callable[[AgentProfile, Game | None, str | None, int | None], Agent]


_BUILDERS: dict[str, _AgentBuilder] = {
    "random": lambda p, g, lbl, seed: make_random(label=lbl, seed=seed),
    "heuristic": lambda p, g, lbl, seed: make_heuristic(game=g, label=lbl),
    "mcts": lambda p, g, lbl, seed: make_mcts(profile=p, label=lbl, seed=seed),
    "mcts_trunc_8_fast": lambda p, g, lbl, seed: make_mcts_trunc_8_fast(
        profile=p,
        label=lbl,
        seed=seed,
    ),
    "is_puct": lambda p, g, lbl, seed: make_is_puct(profile=p, label=lbl, seed=seed),
    "is_puct_fast": lambda p, g, lbl, seed: make_is_puct_fast(
        profile=p,
        label=lbl,
        seed=seed,
    ),
    "alphabeta": lambda p, g, lbl, seed: make_alphabeta(game=g, label=lbl, profile=p),
    "belief_alphabeta": lambda p, g, lbl, seed: make_belief_alphabeta(game=g, label=lbl, seed=seed),
}


def create_agent(
    name: str,
    game: Game | None = None,
    label: str | None = None,
    *,
    profile: AgentProfile = INTERACTIVE,
    seed: int | None = None,
) -> Agent:
    """Build an agent by name, using framework-standard defaults.

    This replaces the five near-identical ``create_agent`` / ``make_...``
    functions that used to live in each CLI and in
    ``interface/registry.py``. Prefer calling this from any new CLI or
    tool; per-site customisation (e.g. the GA tuner's 100-iteration
    MCTS opponent) is expressed through ``profile``.

    Raises:
        UnknownAgentError: if ``name`` is not one of :data:`VALID_AGENT_KEYS`.
    """
    key = name.lower()
    builder = _BUILDERS.get(key)
    if builder is None:
        raise UnknownAgentError(name, available=VALID_AGENT_KEYS)
    return builder(profile, game, label, seed)
