"""Experiment 0: inspect the game environment contract before RL."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from engine.game import GameType
from games.registry import get_game_keys, get_game_spec, make_game
from rl.learn.common.game_metrics import metric_profile_for_game


@dataclass(frozen=True)
class GameProbeConfig:
    game_key: str
    num_players: int | None = None
    seed: int | None = None
    output_path: str | None = None


def run(config: GameProbeConfig) -> dict[str, Any]:
    """Return JSON-safe game contract metadata for one registered game."""

    spec = get_game_spec(config.game_key)
    game = make_game(
        config.game_key,
        num_players=config.num_players,
        seed=config.seed,
    )
    state_probe = _capture("initial_state", game.initial_state)
    state = state_probe.get("value") if state_probe["supported"] else None
    current_player = (
        _capture(
            "current_player",
            lambda: game.current_player(state),
        )
        if state is not None
        else _unsupported("initial_state unavailable")
    )

    player_id = current_player.get("value")
    if not isinstance(player_id, int) or player_id < 0:
        player_id = 0

    report = {
        "experiment": "exp_000_game_probe",
        "game": config.game_key,
        "display_name": spec.display_name,
        "num_players": game.num_players,
        "min_players": spec.min_players,
        "max_players": spec.max_players,
        "game_type": _game_type_flags(game.game_type),
        "is_stochastic": GameType.STOCHASTIC in game.game_type,
        "is_perfect_information": GameType.PERFECT_INFORMATION in game.game_type,
        "is_imperfect_information": GameType.IMPERFECT_INFORMATION in game.game_type,
        "is_zero_sum": GameType.ZERO_SUM in game.game_type,
        "max_game_length": game.max_game_length,
        "current_player_status": _strip_value(current_player),
        "action_space": _action_space_status(game),
        "observation_tensor": _observation_tensor_status(game, state, player_id),
        "legal_actions_mask": _legal_mask_status(game, state),
        "reward_convention": (
            "terminal rewards are normalized to [0, 1]; 1.0 is best, "
            "0.0 is worst, and 0.5 represents a draw or tie where supported"
        ),
        "metric_profile": asdict(metric_profile_for_game(config.game_key)),
    }
    if config.output_path is not None:
        path = Path(config.output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _game_type_flags(game_type: GameType) -> list[str]:
    return [(flag.name or "unknown").lower() for flag in GameType if flag in game_type]


def _action_space_status(game: Any) -> dict[str, Any]:
    probe = _capture("num_distinct_actions", lambda: game.num_distinct_actions)
    if not probe["supported"]:
        return _strip_value(probe)
    return {
        "supported": True,
        "num_distinct_actions": int(probe["value"]),
        "error": None,
    }


def _observation_tensor_status(
    game: Any,
    state: Any | None,
    player_id: int,
) -> dict[str, Any]:
    if state is None:
        return _unsupported("initial_state unavailable")
    probe = _capture(
        "observation_tensor",
        lambda: list(game.observation_tensor(state, player_id)),
    )
    if not probe["supported"]:
        return _strip_value(probe)
    tensor = probe["value"]
    return {
        "supported": True,
        "length": len(tensor),
        "player_id": player_id,
        "error": None,
    }


def _legal_mask_status(game: Any, state: Any | None) -> dict[str, Any]:
    if state is None:
        return _unsupported("initial_state unavailable")
    probe = _capture("legal_actions_mask", lambda: list(game.legal_actions_mask(state)))
    if not probe["supported"]:
        return _strip_value(probe)
    mask = probe["value"]
    return {
        "supported": True,
        "length": len(mask),
        "legal_count": sum(1 for item in mask if item),
        "error": None,
    }


def _capture(label: str, fn: Callable[[], Any]) -> dict[str, Any]:
    try:
        return {
            "supported": True,
            "value": fn(),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - this is a diagnostic probe.
        return {
            "supported": False,
            "value": None,
            "error": f"{type(exc).__name__}: {exc}",
            "label": label,
        }


def _unsupported(error: str) -> dict[str, Any]:
    return {
        "supported": False,
        "error": error,
    }


def _strip_value(probe: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in probe.items() if key != "value"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a registered game RL contract.")
    parser.add_argument("--game", required=True, choices=get_game_keys())
    parser.add_argument("--num-players", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                GameProbeConfig(
                    game_key=args.game,
                    num_players=args.num_players,
                    seed=args.seed,
                    output_path=args.output,
                )
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
