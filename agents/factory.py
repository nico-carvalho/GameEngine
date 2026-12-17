from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, cast, get_args

from agents.base import Agent
from agents.belief_alphabeta_agent import BeliefAlphaBetaAgent
from agents.is_puct_agent import InformationSetPUCTAgent
from agents.mcts_agent import MCTSAgent
from agents.model_catalog import model_keys
from agents.profiles import INTERACTIVE, TOURNAMENT, AgentProfile
from agents.random_agent import RandomAgent
from agents.tree_search_agent import AlphaBetaAgent, default_alphabeta_depth
from agents.weights import make_heuristic
from algorithms.constants import FAST_SEARCH_TIME_LIMIT_SEC
from engine.action_policy import ActionPolicyMode
from engine.errors import UnknownAgentError
from engine.game import Game
from games.registry import find_game_spec, spec_for_game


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
    options: dict[str, Option] = dict(
        action_policy_mode=action_policy_mode, use_game_rollout_policy=use_game_rollout_policy
    )
    if iterations is not None:
        options["iterations"] = iterations
    return cast(
        MCTSAgent,
        AgentRequest("mcts", profile=profile, label=label, overrides=tuple(options.items()))(seed),
    )


def make_is_puct(
    profile: AgentProfile = INTERACTIVE,
    label: str | None = None,
    *,
    iterations: int | None = None,
    time_limit_sec: float | None = None,
    seed: int | None = None,
) -> InformationSetPUCTAgent:
    options: dict[str, Option] = dict(time_limit_sec=time_limit_sec)
    if iterations is not None:
        options["iterations"] = iterations
    return cast(
        InformationSetPUCTAgent,
        AgentRequest("is_puct", profile=profile, label=label, overrides=tuple(options.items()))(
            seed
        ),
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
    options: dict[str, Option] = dict()
    if iterations is not None:
        options["iterations"] = iterations
    if time_limit_sec is not None:
        options["time_limit_sec"] = time_limit_sec
    return cast(
        MCTSAgent,
        AgentRequest(
            "mcts_trunc_8_fast", profile=profile, label=label, overrides=tuple(options.items())
        )(seed),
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
    options: dict[str, Option] = dict()
    if iterations is not None:
        options["iterations"] = iterations
    if time_limit_sec is not None:
        options["time_limit_sec"] = time_limit_sec
    return cast(
        InformationSetPUCTAgent,
        AgentRequest(
            "is_puct_fast", profile=profile, label=label, overrides=tuple(options.items())
        )(seed),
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
    options: dict[str, Option] = dict(action_policy_mode=action_policy_mode)
    if depth is not None:
        options["depth"] = depth
    if time_limit_sec is not None:
        options["time_limit_sec"] = time_limit_sec
    return cast(
        AlphaBetaAgent,
        AgentRequest("alphabeta", profile=profile, label=label, overrides=tuple(options.items()))(
            game=game
        ),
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
    options: dict[str, Option] = dict(num_worlds=num_worlds, risk_lambda=risk_lambda)
    if depth is not None:
        options["depth"] = depth
    return cast(
        BeliefAlphaBetaAgent,
        AgentRequest(
            "belief_alphabeta", profile=INTERACTIVE, label=label, overrides=tuple(options.items())
        )(seed, game=game),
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
    from rl.registry import get_learner

    if game is None or spec_for_game(game).family != "four_in_a_row":
        raise ValueError("The RL agent is currently implemented for 4 in a Row only")
    loader = get_learner(spec_for_game(game).key).policy_value_lookahead
    if loader is None:
        raise ValueError("This game has no state policy")
    agent = RLAgent(
        policy_fn=loader(Path(checkpoint_dir)),
        use_tensor=False,
        label=label or "RL",
    )
    if tactical_guard:
        return TacticalGuardedRLAgent(agent, label=label or "RL Tactical Guarded")
    return agent


VALID_AGENT_KEYS = model_keys(category="framework")

Context = Literal[
    "framework", "arena", "cli", "browser", "tournament", "benchmark", "teacher", "atlas", "scoring"
]
Option = int | float | str | None
_SEARCH = {"iterations", "time_limit_sec", "rollout_truncation_depth"}
_MCTS = _SEARCH | {"reuse_tree", "action_policy_mode", "use_game_rollout_policy"}
_ALLOWED = {
    "random": {"action_policy_mode"},
    "heuristic": {"config_dir", "action_policy_mode"},
    "alphabeta": {"depth", "time_limit_sec", "action_policy_mode"},
    "belief_alphabeta": {"depth", "num_worlds", "risk_lambda"},
    "mcts": _MCTS,
    "mcts_trunc_8_fast": _MCTS,
    "is_puct": _SEARCH,
    "is_puct_fast": _SEARCH,
}
_LABELS = {
    "mcts": "MCTS",
    "is_puct": "IS-PUCT",
    "mcts_trunc_8_fast": "Optimised MCTS (MCTS-Trunc-8)",
    "is_puct_fast": "Optimised IS-PUCT (IS-PUCT-Fast)",
}


def _validate_option(key: str, value: Option) -> None:
    if key in {"reuse_tree", "use_game_rollout_policy"}:
        valid = type(value) is bool
    elif key == "config_dir":
        valid = isinstance(value, str)
    elif key == "action_policy_mode":
        valid = value in (
            ActionPolicyMode.RULES,
            ActionPolicyMode.FILTERED,
            ActionPolicyMode.GUARDED,
            ActionPolicyMode.PRUNED,
        )
    elif key in {"time_limit_sec", "risk_lambda"}:
        valid = (value is None and key == "time_limit_sec") or (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
        )
    else:
        valid = type(value) is int and value >= (-1 if key == "rollout_truncation_depth" else 1)
    if not valid:
        raise ValueError(f"Invalid {key}: {value!r}")


@dataclass(frozen=True)
class AgentRequest:
    """Picklable recipe for one raw seat. Only match/session code prepares private views.

    Overrides are explicit pairs so an omitted time limit inherits the profile,
    while None clears it. Neither determinization nor unsafe reuse is configurable here.
    """

    model: str
    context: Context = "framework"
    profile: AgentProfile = INTERACTIVE
    label: str | None = None
    overrides: tuple[tuple[str, Option], ...] = ()

    def __post_init__(self) -> None:
        key = self.model.lower()
        if key not in VALID_AGENT_KEYS or key not in _ALLOWED:
            raise UnknownAgentError(self.model, available=VALID_AGENT_KEYS)
        if self.context not in get_args(Context):
            raise ValueError(f"Unknown agent context: {self.context}")
        if len(dict(self.overrides)) != len(self.overrides):
            raise ValueError("Duplicate override")
        for name, value in self.overrides:
            if name not in _ALLOWED[key]:
                raise ValueError(f"Unsupported option for {key}: {name}")
            _validate_option(name, value)
            if key.startswith("mcts") and name == "time_limit_sec" and value == 0:
                raise ValueError("MCTS time_limit_sec must be positive or None")

    def __call__(self, seed: int | None = None, *, game: Game | None = None) -> Agent:
        agent = self._build(seed, game)
        agent.play_profile = self.profile
        return agent

    def _build(self, seed: int | None, game: Game | None, **custom: Any) -> Agent:
        """Also accept explicitly supplied legacy constructor hooks, e.g. evaluators."""
        key = self.model.lower()
        options: dict[str, Any] = dict(self.overrides)
        options.update(custom)
        if key == "random":
            return make_random(label=self.label, seed=seed, **options)
        if key == "heuristic":
            return make_heuristic(game, label=self.label, **options)
        if key in {"alphabeta", "belief_alphabeta"}:
            if "depth" not in options:
                options["depth"] = default_alphabeta_depth(game)
            if key == "belief_alphabeta":
                return BeliefAlphaBetaAgent(
                    label=self.label or "BeliefAlphaBeta", seed=seed, **options
                )
            budget = self.profile.alphabeta_time_limit_sec
            if budget is None and self._play_solitaire(game):
                budget = FAST_SEARCH_TIME_LIMIT_SEC
            options.setdefault("time_limit_sec", budget)
            options.setdefault(
                "iterative_deepening",
                self.context != "benchmark" and options["time_limit_sec"] is not None,
            )
            options.setdefault("use_transposition_table", self.context != "teacher")
            return AlphaBetaAgent(label=self.label or "AlphaBeta", **options)
        fast = key in {"is_puct_fast", "mcts_trunc_8_fast"}
        options.setdefault("rollout_truncation_depth", 8 if fast else -1)
        if fast:
            options.setdefault("time_limit_sec", FAST_SEARCH_TIME_LIMIT_SEC)
            options.setdefault("adaptive_stopping", True)
        options["label"] = self.label or _LABELS[key]
        budget_n = self.profile.mcts_iterations
        if key in {"is_puct", "is_puct_fast"}:
            options.setdefault("iterations", min(budget_n, 50 if fast else 100))
            return InformationSetPUCTAgent(seed=seed, **options)
        options.setdefault("iterations", budget_n)
        options.setdefault("reuse_tree", self.context != "teacher")
        if key == "mcts" and self._play_solitaire(game):
            options.setdefault("action_policy_mode", ActionPolicyMode.RULES)
            options.setdefault("use_game_rollout_policy", False)
        return MCTSAgent(seed=seed, **options)

    def _play_solitaire(self, game: Game | None) -> bool:
        return (
            self.context not in {"teacher", "benchmark"}
            and self.profile.name in {INTERACTIVE.name, TOURNAMENT.name}
            and game is not None
            and (spec := find_game_spec(game)) is not None
            and spec.family == "solitaire"
        )


def build_legacy_agent(
    model: str, game: Game | None, seed: int | None, label: str | None, **options: Any
) -> Agent:
    """Validate shared options as usual, preserving old constructor hooks."""
    if options.pop("allow_imperfect_reuse", False):
        raise ValueError("Unsafe tree reuse is not supported by tournament factories")
    overrides = tuple((k, options.pop(k)) for k in tuple(options) if k in _ALLOWED[model])
    request = AgentRequest(model, "tournament", TOURNAMENT, label, overrides)
    if model == "heuristic" and "evaluator" in options:
        from agents.heuristic_agent import HeuristicAgent

        return HeuristicAgent(label=label, **dict(overrides), **options)
    return request._build(seed, game, **options)


def create_agent(
    name: str,
    game: Game | None = None,
    label: str | None = None,
    *,
    profile: AgentProfile = INTERACTIVE,
    seed: int | None = None,
    context: Context = "framework",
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
    return AgentRequest(name, context, profile=profile, label=label)(game=game, seed=seed)
