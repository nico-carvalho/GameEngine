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


def neural_leaf_value_fn(value_fn: ValueFn):
    """Adapt ``value_fn(game, state, player) -> [-1, 1]`` for MCTS rollouts."""

    def _leaf(game: Game, state: Any) -> dict[int, float]:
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
        raise RuntimeError(
            "PyTorch is required to load a neural 4IR value checkpoint."
        ) from exc

    from rl.four_in_a_row_cnn import latest_checkpoint_path
    from rl.four_in_a_row_models import MODEL_TINY, build_four_in_a_row_model

    path = Path(checkpoint_path) if checkpoint_path is not None else latest_checkpoint_path(checkpoint_dir)
    if not path.exists():
        raise FileNotFoundError(f"4IR value checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu")
    rows = int(payload.get("rows", 6))
    cols = int(payload.get("cols", 7))
    model = build_four_in_a_row_model(
        str(payload.get("model_kind", MODEL_TINY)),
        rows=rows,
        cols=cols,
        channels=int(payload.get("channels", 64)),
        blocks=int(payload.get("residual_blocks", 4)),
    )
    model.load_state_dict(payload["model_state"])
    model.eval()

    def _value_fn(game: Game, state: Any, player_id: int) -> float:
        if getattr(state, "rows", rows) != rows or getattr(state, "cols", cols) != cols:
            raise ValueError(
                "Checkpoint board shape does not match MCTS state: "
                f"checkpoint={rows}x{cols}, state={getattr(state, 'rows', '?')}x{getattr(state, 'cols', '?')}"
            )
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

    temp = max(temperature, 1e-6)
    weights = {action_id: visits[action_id] ** (1.0 / temp) for action_id in visits}
    total = sum(weights.values())
    if total <= 0.0:
        uniform = 1.0 / len(legal)
        for action in legal:
            policy[game.action_to_int(state, action)] = uniform
        return policy
    for action_id, weight in weights.items():
        policy[action_id] = weight / total
    return policy
