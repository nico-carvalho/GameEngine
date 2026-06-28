"""Registries for games, view adapters, and agents used by the visual shell.

The shell (session manager, server) only talks through these registries — it
never imports concrete games or agents directly. Adding a new game is a
matter of:

1. Writing a :class:`GameViewAdapter` subclass.
2. Adding the game to :mod:`games.registry` (if not already present).
3. Registering the view adapter + options schema in :func:`_build_view_registry`.
4. Writing a JavaScript renderer class with the same ``game_type`` key.

The agent factories are delegated to :mod:`agents.defaults` so the web shell,
CLIs and the parallel runner all use the same agent-creation logic (no more
five copies of ``MCTSAgent(iterations=500, …)``).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable

from agents.base import Agent
from agents.defaults import INTERACTIVE
from agents.defaults import create_agent as _create_framework_agent
from agents.defaults import make_alphabeta, make_mcts
from agents.is_puct_agent import InformationSetPUCTAgent
from agents.mcts_agent import MCTSAgent
from engine.action_policy import ActionPolicyMode
from engine.game import Game
from games import registry as game_catalog
from interface.view_adapter import GameViewAdapter

# ---------------------------------------------------------------------------\
# Game registry (shell-specific extension of games.registry)
# ---------------------------------------------------------------------------\


@dataclass
class GameSpec:
    """Descriptor for a playable game, including shell-specific metadata.

    Wraps a :class:`games.registry.GameSpec` with the extras the visual
    shell needs (view adapter, JSON-exposed options schema). The underlying
    ``core_spec`` is the single source of truth for game construction.
    """

    core_spec: game_catalog.GameSpec
    adapter_factory: Callable[[], GameViewAdapter]
    #: Extra game_factory kwargs exposed to the client (e.g. ``point_limit``).
    options_schema: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return self.core_spec.key

    @property
    def display_name(self) -> str:
        return self.core_spec.display_name

    @property
    def min_players(self) -> int:
        return self.core_spec.min_players

    @property
    def max_players(self) -> int:
        return self.core_spec.max_players

    @property
    def default_players(self) -> int:
        return self.core_spec.default_players

    def make_game(
        self,
        num_players: int,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> Game:
        """Instantiate a fresh game.

        Filters ``options`` against ``options_schema`` so clients can't
        smuggle arbitrary kwargs into the game constructor.
        """
        filtered_options: dict[str, Any] | None = None
        if options:
            filtered_options = {
                k: v for k, v in options.items() if k in self.options_schema
            }
        return self.core_spec.instantiate(
            num_players=num_players,
            seed=seed,
            extra=filtered_options,
        )


# ---------------------------------------------------------------------------\
# Agent registry
# ---------------------------------------------------------------------------\


@dataclass
class AgentSpec:
    """Descriptor for an agent available in the shell."""

    key: str
    display_name: str
    #: ``(game, label) -> Agent`` factory. ``None`` means "human player".
    factory: Callable[[Game, str], Agent] | None
    #: Optional game-key allow-list. ``None`` means available for every game.
    supported_games: Sequence[str] | None = None

    @property
    def is_human(self) -> bool:
        return self.factory is None


def _interactive_agent_factory(kind: str) -> Callable[[Game, str], Agent]:
    """Bind :func:`agents.defaults.create_agent` to the ``INTERACTIVE`` profile.

    The web shell is always in "human is waiting" mode, so it uses
    the interactive profile (higher MCTS budget, larger PIMC ensemble).
    """
    def _factory(game: Game, label: str) -> Agent:
        if game.name == "Solitaire" and kind == "alphabeta":
            return make_alphabeta(
                game=game,
                label=label,
                profile=INTERACTIVE,
                action_policy_mode=ActionPolicyMode.RULES,
            )
        if game.name == "Solitaire" and kind == "mcts":
            return make_mcts(
                profile=INTERACTIVE,
                label=label,
                action_policy_mode=ActionPolicyMode.RULES,
                use_game_rollout_policy=False,
            )
        return _create_framework_agent(kind, game=game, label=label, profile=INTERACTIVE)
    return _factory


def _is_puct_factory(
    *,
    iterations: int,
    rollout_truncation_depth: int,
    c_puct: float = 1.0,
) -> Callable[[Game, str], Agent]:
    def _factory(game: Game, label: str) -> Agent:
        return InformationSetPUCTAgent(
            iterations=iterations,
            rollout_truncation_depth=rollout_truncation_depth,
            c_puct=c_puct,
            label=label,
        )
    return _factory


def _mcts_trunc_factory(
    *,
    iterations: int,
    rollout_truncation_depth: int,
    reuse_tree: bool = True,
) -> Callable[[Game, str], Agent]:
    def _factory(game: Game, label: str) -> Agent:
        return MCTSAgent(
            iterations=iterations,
            rollout_truncation_depth=rollout_truncation_depth,
            reuse_tree=reuse_tree,
            label=label,
        )
    return _factory


DEFAULT_AGENTS: dict[str, AgentSpec] = {
    "human": AgentSpec("human", "Human", None),
    "random": AgentSpec("random", "Random", _interactive_agent_factory("random")),
    "heuristic": AgentSpec("heuristic", "Heuristic", _interactive_agent_factory("heuristic")),
    "heuristic_tuned": AgentSpec(
        "heuristic_tuned",
        "Tuned Heuristic",
        _interactive_agent_factory("heuristic_tuned"),
    ),
    "mcts": AgentSpec("mcts", "MCTS", _interactive_agent_factory("mcts")),
    "is_puct": AgentSpec("is_puct", "IS-PUCT", _interactive_agent_factory("is_puct")),
    "alphabeta": AgentSpec("alphabeta", "Alpha-Beta", _interactive_agent_factory("alphabeta")),
    "belief_alphabeta": AgentSpec(
        "belief_alphabeta",
        "Belief Alpha-Beta",
        _interactive_agent_factory("belief_alphabeta"),
    ),
    "st_is_puct_pg": AgentSpec(
        "st_is_puct_pg",
        "ST IS-PUCT-PG",
        _is_puct_factory(iterations=100, rollout_truncation_depth=12),
        supported_games=("schotten_totten",),
    ),
    "mcts_trunc_8_fast": AgentSpec(
        "mcts_trunc_8_fast",
        "MCTS-Trunc-8 Fast",
        _mcts_trunc_factory(iterations=INTERACTIVE.mcts_iterations, rollout_truncation_depth=8),
    ),
    "mcts_trunc_30_long": AgentSpec(
        "mcts_trunc_30_long",
        "MCTS-Trunc-30 Long",
        _mcts_trunc_factory(iterations=INTERACTIVE.mcts_iterations, rollout_truncation_depth=30),
    ),
    "is_puct_fast": AgentSpec(
        "is_puct_fast",
        "IS-PUCT Fast",
        _is_puct_factory(iterations=100, rollout_truncation_depth=-1),
    ),
    "is_puct_strong": AgentSpec(
        "is_puct_strong",
        "IS-PUCT Strong",
        _is_puct_factory(iterations=150, rollout_truncation_depth=-1),
    ),
    "kingdomino_mcts_trunc_8": AgentSpec(
        "kingdomino_mcts_trunc_8",
        "Kingdomino MCTS-Trunc-8",
        _mcts_trunc_factory(iterations=150, rollout_truncation_depth=8),
        supported_games=("kingdomino",),
    ),
    "kingdomino_mcts_trunc_30": AgentSpec(
        "kingdomino_mcts_trunc_30",
        "Kingdomino MCTS-Trunc-30",
        _mcts_trunc_factory(iterations=150, rollout_truncation_depth=30),
        supported_games=("kingdomino",),
    ),
    "kingdomino_is_puct_strong": AgentSpec(
        "kingdomino_is_puct_strong",
        "Kingdomino IS-PUCT Strong",
        _is_puct_factory(iterations=100, rollout_truncation_depth=-1),
        supported_games=("kingdomino",),
    ),
    "rl": AgentSpec(
        "rl",
        "RL",
        _interactive_agent_factory("rl"),
        supported_games=("four_in_a_row",),
    ),
}


# ---------------------------------------------------------------------------\
# View registry (shell-specific)
# ---------------------------------------------------------------------------\


_GAME_REGISTRY: dict[str, GameSpec] = {}


def _build_view_registry() -> dict[str, GameSpec]:
    """Attach view adapters and options schemas to the core game catalog.

    The core game specs (which know about constructors and player counts)
    live in :mod:`games.registry`; this function only adds what the shell
    needs on top.
    """
    from interface.adapters.four_in_a_row_view import FourInARowView
    from interface.adapters.kingdomino_view import KingdominoView
    from interface.adapters.odin_view import OdinView
    from interface.adapters.schotten_totten_view import SchottenTottenView
    from interface.adapters.solitaire_view import SolitaireView

    adapters: dict[str, Callable[[], GameViewAdapter]] = {
        "four_in_a_row": FourInARowView,
        "schotten_totten": SchottenTottenView,
        "kingdomino": KingdominoView,
        "odin": OdinView,
        "solitaire": SolitaireView,
    }
    options: dict[str, dict[str, Any]] = {
        "four_in_a_row": {},
        "schotten_totten": {},
        "kingdomino": {"board_size": {"type": "int", "default": 5}},
        "odin": {"point_limit": {"type": "int", "default": 15}},
        "solitaire": {},
    }

    registry: dict[str, GameSpec] = {}
    for key in game_catalog.get_game_keys():
        adapter = adapters.get(key)
        if adapter is None:
            # Game registered in the core catalog but no view adapter yet —
            # skip rather than crash: CLIs can still use it.
            continue
        registry[key] = GameSpec(
            core_spec=game_catalog.get_game_spec(key),
            adapter_factory=adapter,
            options_schema=options.get(key, {}),
        )
    return registry


def get_game_registry() -> dict[str, GameSpec]:
    """Return the registry, building it on first access."""
    if not _GAME_REGISTRY:
        _GAME_REGISTRY.update(_build_view_registry())
    return _GAME_REGISTRY


def list_games_manifest() -> list[dict[str, Any]]:
    """Return a JSON-serializable manifest of available games."""
    return [
        {
            "key": spec.key,
            "display_name": spec.display_name,
            "min_players": spec.min_players,
            "max_players": spec.max_players,
            "default_players": spec.default_players,
            "options": spec.options_schema,
        }
        for spec in get_game_registry().values()
    ]


def list_agents_manifest() -> list[dict[str, Any]]:
    """Return a JSON-serializable manifest of available agents."""
    return [
        {
            "key": spec.key,
            "display_name": spec.display_name,
            "is_human": spec.is_human,
            "supported_games": list(spec.supported_games) if spec.supported_games else None,
        }
        for spec in DEFAULT_AGENTS.values()
    ]


def get_game_spec(key: str) -> GameSpec:
    """Look up a ``GameSpec`` by key."""
    registry = get_game_registry()
    if key not in registry:
        raise KeyError(f"Unknown game: {key}")
    return registry[key]


def get_agent_spec(key: str) -> AgentSpec:
    """Look up an ``AgentSpec`` by key."""
    if key not in DEFAULT_AGENTS:
        raise KeyError(f"Unknown agent: {key}")
    return DEFAULT_AGENTS[key]


def random_seed() -> int:
    """Convenience helper for generating session seeds."""
    return random.randint(1, 2**31 - 1)
