"""MCTS helpers for neural-MCTS and AlphaZero-style targets."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from algorithms.mcts.search import MCTSSearch
from engine.game import Game
from rl.learn.common.encoding import encode_board_planes

ValueFn = Callable[[Game, Any, int], float]


def neural_leaf_value_fn(value_fn: ValueFn) -> Callable[[Game, Any], dict[int, float]]:
    """Adapt ``value_fn(game, state, player) -> [-1, 1]`` for MCTS rollouts."""

    def _leaf(game: Game, state: Any) -> dict[int, float]:
        from games.four_in_a_row.game import FourInARowGame

        if game.is_terminal(state):
            return game.rewards(state)
        if isinstance(game, FourInARowGame):
            pid = game.current_player(state)
            reward = max(0.0, min(1.0, 0.5 * (value_fn(game, state, pid) + 1.0)))
            return {pid: reward, 1 - pid: 1.0 - reward}
        return {
            player_id: max(0.0, min(1.0, 0.5 * (value_fn(game, state, player_id) + 1.0)))
            for player_id in range(game.num_players)
        }

    return _leaf


def load_four_in_a_row_value_fn(
    checkpoint_path: str | Path | None = None,
    *,
    checkpoint_dir: str | Path = "checkpoints",
) -> ValueFn:
    """Load the production 4IR policy/value checkpoint as an MCTS value hook."""

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to load a neural 4IR value checkpoint.") from exc

    from rl.four_in_a_row_cnn import latest_checkpoint_path, load_snapshot

    path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else latest_checkpoint_path(checkpoint_dir)
    )
    model = load_snapshot(path).model
    rows, cols, connect = 6, 7, 4

    def _value_fn(game: Game, state: Any, player_id: int) -> float:
        if getattr(state, "rows", rows) != rows or getattr(state, "cols", cols) != cols:
            raise ValueError(
                "Checkpoint board shape does not match MCTS state: "
                f"checkpoint={rows}x{cols}, state={getattr(state, 'rows', '?')}x{getattr(state, 'cols', '?')}"
            )
        if getattr(state, "connect", None) != connect:
            raise ValueError("Checkpoint connect length does not match MCTS state")
        planes = encode_board_planes(state, player_id)
        x = torch.tensor([planes], dtype=torch.float32)
        with torch.no_grad():
            _, value = model(x)
        return max(-1.0, min(1.0, float(value.item())))

    return _value_fn


def mcts_visit_policy(
    game: Game,
    state: Any,
    *,
    iterations: int = 64,
    exploration: float = math.sqrt(2.0),
    temperature: float = 1.0,
    value_fn: ValueFn | None = None,
    seed: int | None = None,
) -> list[float]:
    """Run MCTS and return a policy target over the global action space."""

    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if game.is_terminal(state):
        return [0.0] * game.num_distinct_actions
    search = MCTSSearch(
        iterations=iterations,
        exploration=exploration,
        value_fn=neural_leaf_value_fn(value_fn) if value_fn is not None else None,
        rollout_truncation_depth=0,
        seed=seed,
    )
    result = search.search_result(game, state)
    policy = [0.0] * game.num_distinct_actions
    legal = game.legal_actions(state)
    if not legal:
        return policy

    visits: dict[int, float] = {}
    for action in legal:
        score = result.action_scores.get(action)
        action_id = game.action_to_int(state, action)
        visits[action_id] = float(score.visits if score is not None else 0)

    if result.chosen_action is not None and not any(value > 0.0 for value in visits.values()):
        policy[game.action_to_int(state, result.chosen_action)] = 1.0
        return policy

    if temperature <= 0.0:
        best_action_id = max(visits, key=lambda action_id: visits[action_id])
        policy[best_action_id] = 1.0
        return policy

    peak = max(visits.values()) or 1.0
    weights = {a: (count / peak) ** (1.0 / temperature) for a, count in visits.items()}
    total = sum(weights.values())
    if total <= 0.0:
        uniform = 1.0 / len(legal)
        for action in legal:
            policy[game.action_to_int(state, action)] = uniform
        return policy
    for action_id, weight in weights.items():
        policy[action_id] = weight / total
    return policy
