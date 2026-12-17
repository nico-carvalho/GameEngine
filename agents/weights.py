"""Variant-specific config selection and heuristic evaluation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agents.heuristic_agent import HeuristicAgent
from engine.action_policy import ActionPolicyMode
from engine.config_registry import ConfigRegistry
from engine.game import Game
from games.registry import find_game_spec, spec_for_game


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
    spec = find_game_spec(game) if game is not None else None
    if game is None or spec is None:
        if game is not None and weights is not None:
            raise ValueError("Explicit weights require a registered game")
        return HeuristicAgent(label=label or "Heuristic", action_policy_mode=action_policy_mode)
    weights = (
        weights if weights is not None else load_best_heuristic_weights(game, config_dir=config_dir)
    )
    evaluator = (
        _weighted_heuristic_evaluator(_game_config_key(game), weights)
        if weights is not None
        else None
    )
    if spec.family == "solitaire":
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
    return spec_for_game(game).family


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
    return spec_for_game(game).key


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
