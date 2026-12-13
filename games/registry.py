"""Single source of truth for available games.

Before this module existed, six CLIs (``play_game``, ``run_tournament``,
``benchmark_agents``, ``profile_game``, ``tune_heuristic``, ``train_rl``),
``engine.parallel.GameFactory``, and ``interface.registry`` each had their
own ``GAME_REGISTRY`` dict plus their own copy of the ST-takes-no-num-players-
but-KD-and-Odin-do branching. Adding a fourth game required editing all
eight places; removing one required finding all of them.

Everything now routes through this module. Adding a new game is a single
``_SPECS[...]`` entry plus (optional) a custom ``kwargs_from_args`` if the
game takes constructor arguments that don't match the default pattern.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from engine.errors import UnknownGameError
from engine.game import Game

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


#: Constructor signature: ``(num_players, seed, **options) -> Game``. Each
#: game spec adapts its own constructor shape through ``build_kwargs``.
GameFactory = Callable[..., Game]


@dataclass(frozen=True)
class GameSpec:
    """Descriptor for one registered game.

    Attributes:
        key:            The CLI-safe identifier (e.g. ``"schotten_totten"``).
        display_name:   Human-readable name (e.g. ``"Schotten Totten"``).
        game_factory:   The ``Game`` subclass or any callable returning a
                        fresh ``Game`` instance.
        min_players:    Minimum supported player count.
        max_players:    Maximum supported player count.
        default_players:Default player count when the caller does not pick.
        takes_num_players: True for games whose constructor accepts
                        ``num_players=`` (Kingdomino, Odin). False for games
                        that are strictly N-player (Schotten Totten).
    """

    key: str
    display_name: str
    game_factory: GameFactory
    min_players: int
    max_players: int
    default_players: int
    takes_num_players: bool

    def build_kwargs(
        self,
        num_players: int | None,
        seed: int | None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Assemble the constructor kwargs for this game.

        Normalises the CLI/registry call sites so every caller can do
        ``make_game(key, num_players=N, seed=S)`` without knowing whether
        the game accepts ``num_players``. Unknown kwargs are passed through
        from ``extra`` to support per-game options (e.g. Kingdomino's
        ``board_size``, Odin's ``point_limit``).
        """
        kwargs: dict[str, Any] = {}
        if seed is not None:
            kwargs["seed"] = seed
        if self.takes_num_players:
            kwargs["num_players"] = num_players if num_players is not None else self.default_players
        elif num_players is not None and num_players != self.default_players:
            raise ValueError(
                f"{self.display_name} only supports {self.default_players} players "
                f"(got num_players={num_players})."
            )
        if extra:
            kwargs.update(extra)
        return kwargs

    def instantiate(
        self,
        num_players: int | None = None,
        seed: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Game:
        """Build a ``Game`` using ``build_kwargs``."""
        return self.game_factory(**self.build_kwargs(num_players, seed, extra))


# ---------------------------------------------------------------------------
# Lazy registry
# ---------------------------------------------------------------------------


# Lazily populated because importing a game module pulls in its whole rules
# engine (numpy, frozenset caches, etc.), which CLIs that only need the
# *list* of game keys shouldn't pay for.
_REGISTRY: dict[str, GameSpec] = {}


def _build_registry() -> dict[str, GameSpec]:
    from games.checkers.game import CheckersGame
    from games.four_in_a_row.game import FourInARowGame
    from games.kingdomino.game import KingdominoGame
    from games.odin.game import OdinGame
    from games.schotten_totten.game import SchottenTottenGame
    from games.solitaire.game import SolitaireGame

    return {
        "checkers": GameSpec(
            key="checkers",
            display_name="Checkers (International)",
            game_factory=CheckersGame,
            min_players=2,
            max_players=2,
            default_players=2,
            takes_num_players=False,
        ),
        "four_in_a_row": GameSpec(
            key="four_in_a_row",
            display_name="4 in a Row",
            game_factory=FourInARowGame,
            min_players=2,
            max_players=2,
            default_players=2,
            takes_num_players=False,
        ),
        "schotten_totten": GameSpec(
            key="schotten_totten",
            display_name="Schotten Totten",
            game_factory=SchottenTottenGame,
            min_players=2,
            max_players=2,
            default_players=2,
            takes_num_players=False,
        ),
        "kingdomino": GameSpec(
            key="kingdomino",
            display_name="Kingdomino",
            game_factory=KingdominoGame,
            min_players=2,
            max_players=4,
            default_players=2,
            takes_num_players=True,
        ),
        "odin": GameSpec(
            key="odin",
            display_name="Odin",
            game_factory=OdinGame,
            min_players=2,
            max_players=6,
            default_players=2,
            takes_num_players=True,
        ),
        "solitaire": GameSpec(
            key="solitaire",
            display_name="Classic Klondike (King-only)",
            game_factory=SolitaireGame,
            min_players=1,
            max_players=1,
            default_players=1,
            takes_num_players=False,
        ),
        "solitaire_legacy": GameSpec(
            key="solitaire_legacy",
            display_name="Solitaire legacy (any-rank empty columns)",
            game_factory=lambda **kwargs: SolitaireGame(rules_variant="legacy_any_rank", **kwargs),
            min_players=1,
            max_players=1,
            default_players=1,
            takes_num_players=False,
        ),
    }


def _registry() -> dict[str, GameSpec]:
    if not _REGISTRY:
        _REGISTRY.update(_build_registry())
    return _REGISTRY


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_game_keys() -> tuple[str, ...]:
    """Return the canonical keys, in stable order, for every registered game."""
    return tuple(_registry().keys())


def get_game_spec(key: str) -> GameSpec:
    """Look up a :class:`GameSpec` by key.

    Raises:
        UnknownGameError: if ``key`` is unknown. Multiply-inherits from
            ``KeyError`` so legacy ``except KeyError`` blocks still catch it.
    """
    reg = _registry()
    if key not in reg:
        raise UnknownGameError(key, available=tuple(reg.keys()))
    return reg[key]


def make_game(
    key: str,
    num_players: int | None = None,
    seed: int | None = None,
    **extra: Any,
) -> Game:
    """Instantiate a game by key.

    This is the only way CLIs, the parallel runner, and the web shell
    should create games — it hides the per-game constructor idiosyncrasies
    behind a single uniform signature.
    """
    return get_game_spec(key).instantiate(num_players=num_players, seed=seed, extra=extra or None)


def list_games_manifest() -> list[dict[str, Any]]:
    """Return a JSON-serialisable manifest of registered games.

    Used by the web shell to populate the game-selection dropdown. Any
    new game registered via ``_build_registry`` becomes selectable for
    free — no per-game code lives in the shell.
    """
    return [
        {
            "key": spec.key,
            "display_name": spec.display_name,
            "min_players": spec.min_players,
            "max_players": spec.max_players,
            "default_players": spec.default_players,
        }
        for spec in _registry().values()
    ]
