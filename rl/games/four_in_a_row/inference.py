"""Frozen snapshots, policies and value inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from games.four_in_a_row.game import FourInARowGame
from games.four_in_a_row.state import FourInARowState
from rl.games.four_in_a_row.checkpoints import (
    _checkpoint_payload,
)
from rl.games.four_in_a_row.config import (
    latest_checkpoint_path,
)
from rl.games.four_in_a_row.encoding import (
    encode_state_planes,
    planes_from_observation_tensor,
)
from rl.games.four_in_a_row.models import MODEL_TINY, build_four_in_a_row_model
from rl.games.four_in_a_row.optimization import (
    _require_torch,
)
from rl.torch_backend import torch


@dataclass(frozen=True)
class InferenceSnapshot:
    payload: dict[str, Any]
    model: Any
    sha256: str


def load_snapshot(path: Path) -> InferenceSnapshot:
    _require_torch()
    payload = _checkpoint_payload(path)
    rows, cols = 6, 7
    model = build_four_in_a_row_model(
        str(payload.get("model_kind", MODEL_TINY)),
        rows=rows,
        cols=cols,
        channels=int(payload.get("channels", 64)),
        blocks=int(payload.get("residual_blocks", 4)),
    )
    model.load_state_dict(payload["model_state"])
    model.eval()

    return InferenceSnapshot(payload, model, payload["_sha256"])


def load_four_in_a_row_policy_fn(
    checkpoint_path: str | Path | None = None,
    *,
    checkpoint_dir: str | Path = "checkpoints",
    _snapshot: InferenceSnapshot | None = None,
    temperature: float = 0.0,
) -> Any:
    """Load a checkpoint and return an ``RLAgent`` tensor policy callable."""
    snapshot = _snapshot or load_snapshot(
        Path(checkpoint_path)
        if checkpoint_path is not None
        else latest_checkpoint_path(checkpoint_dir)
    )
    model = snapshot.model
    rows, cols = 6, 7

    def _policy(observation_tensor: Sequence[float], legal_mask: Sequence[int]) -> int:
        planes = planes_from_observation_tensor(observation_tensor, rows, cols)
        x = torch.tensor([planes], dtype=torch.float32)
        mask = torch.tensor(list(legal_mask), dtype=torch.bool)
        with torch.no_grad():
            logits, _ = model(x)
            logits = logits[0]
            logits = logits.masked_fill(~mask, -1e9)
            if temperature <= 0:
                return int(torch.argmax(logits).item())
            probs = torch.softmax(logits / max(temperature, 1e-6), dim=0)
            return int(torch.multinomial(probs, num_samples=1).item())

    return _policy


def load_four_in_a_row_policy_value_fn(
    checkpoint_path: str | Path | None = None,
    *,
    checkpoint_dir: str | Path = "checkpoints",
    _snapshot: InferenceSnapshot | None = None,
) -> Any:
    """Load a checkpoint and return ``(policy_probs, value)`` inference."""
    snapshot = _snapshot or load_snapshot(
        Path(checkpoint_path)
        if checkpoint_path is not None
        else latest_checkpoint_path(checkpoint_dir)
    )
    model = snapshot.model
    rows, cols = 6, 7

    def _infer(
        observation_tensor: Sequence[float],
        legal_mask: Sequence[int],
    ) -> tuple[list[float], float]:
        planes = planes_from_observation_tensor(observation_tensor, rows, cols)
        x = torch.tensor([planes], dtype=torch.float32)
        mask = torch.tensor(list(legal_mask), dtype=torch.bool)
        with torch.no_grad():
            logits, value = model(x)
            masked = logits[0].masked_fill(~mask, -1e9)
            probs = torch.softmax(masked, dim=0)
        return [float(v) for v in probs.tolist()], float(value.item())

    return _infer


def load_four_in_a_row_state_policy_fn(
    checkpoint_path: str | Path | None = None,
    *,
    checkpoint_dir: str | Path = "checkpoints",
    _snapshot: InferenceSnapshot | None = None,
    policy_weight: float = 0.10,
) -> Any:
    """Load a checkpoint and return a game/state pure-neural selector.

    The selector is still "pure RL": it uses only the trained policy/value
    network and legal apply/undo. It does not call heuristics, forced-action
    guards, AlphaBeta, or MCTS. For each legal move it evaluates the child
    state from the next player's perspective and negates that value back to
    the acting player; a small root policy log-probability term breaks ties
    and preserves learned priors.
    """
    snapshot = _snapshot or load_snapshot(
        Path(checkpoint_path)
        if checkpoint_path is not None
        else latest_checkpoint_path(checkpoint_dir)
    )
    model = snapshot.model
    rows, cols = 6, 7

    def _selector(game: FourInARowGame, state: FourInARowState) -> int | None:
        if (state.rows, state.cols) != (rows, cols) or state.connect != 4:
            raise ValueError("Checkpoint board shape or connect length does not match policy state")
        legal = game.legal_actions(state)
        if not legal:
            return None
        player_id = game.current_player(state)
        root_planes = encode_state_planes(state, player_id)
        root_x = torch.tensor([root_planes], dtype=torch.float32)
        root_mask = torch.tensor(game.legal_actions_mask(state), dtype=torch.bool)
        with torch.no_grad():
            root_logits, _ = model(root_x)
            root_logits = root_logits[0].masked_fill(~root_mask, -1e9)
            log_probs = torch.log_softmax(root_logits, dim=0)

        best_action = legal[0]
        best_score = -float("inf")
        for action in legal:
            undo = game.apply_action(state, action)
            try:
                if game.is_terminal(state):
                    value = 2.0 * game.rewards(state).get(player_id, 0.5) - 1.0
                else:
                    next_player = game.current_player(state)
                    child_planes = encode_state_planes(state, next_player)
                    child_x = torch.tensor([child_planes], dtype=torch.float32)
                    with torch.no_grad():
                        _, child_value = model(child_x)
                    value = -float(child_value.item())
            finally:
                game.undo_action(state, undo)

            score = value + policy_weight * float(log_probs[action].item())
            if score > best_score:
                best_score = score
                best_action = action
        return best_action

    return _selector
