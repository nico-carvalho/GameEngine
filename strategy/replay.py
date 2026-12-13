"""Exact reconstruction and verification of recorded strategy matches."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from games.registry import make_game
from strategy.adapters.base import StrategyGameAdapter
from strategy.adapters.registry import get_strategy_adapter
from strategy.store import StrategyStore
from strategy.types import require_supported_run


@dataclass(frozen=True)
class ReplayVerification:
    match_id: str
    turns: int
    winner: int | None
    rewards: dict[int, float]
    verified: bool


def replay_match(store: StrategyStore, match_id: str) -> ReplayVerification:
    require_supported_run(store.run_payload(), replay=True)
    rows = store.rows("SELECT * FROM matches WHERE match_id=?", (match_id,))
    if not rows:
        raise KeyError(match_id)
    record = rows[0]
    game = make_game(
        record["game_key"],
        num_players=int(record["player_count"]),
        seed=int(record["seed"]),
    )
    state = game.initial_state()
    adapter = get_strategy_adapter(record["game_key"])
    if record["intervention"]:
        sequence_raw = record.get("treatment_actions_json")
        legacy_raw = record.get("treatment_action_json")
        if sequence_raw:
            forced_actions = json.loads(sequence_raw)
        elif legacy_raw:
            forced_actions = [json.loads(legacy_raw)]
        else:
            raise ValueError("legacy intervention has no replayable treatment action")
        for raw_action in forced_actions:
            action = _match_action(adapter, game.legal_actions(state), raw_action)
            game.apply_action(state, action)

    events = []
    for row in store.rows("SELECT turn,action_json FROM decisions WHERE match_id=?", (match_id,)):
        events.append((row["turn"], False, json.loads(row["action_json"])))
    for row in store.rows(
        "SELECT turn,action_json FROM chance_events WHERE match_id=?", (match_id,)
    ):
        events.append((row["turn"], True, json.loads(row["action_json"])))
    events.sort(key=lambda item: item[0])
    for expected_turn, (turn, is_chance, raw_action) in enumerate(events):
        if turn != expected_turn:
            raise ValueError(f"non-contiguous replay turn: expected {expected_turn}, got {turn}")
        if is_chance != game.is_chance_node(state):
            raise ValueError(f"chance/decision mismatch at turn {turn}")
        actions = (
            [action for action, _probability in game.chance_outcomes(state)]
            if is_chance
            else game.legal_actions(state)
        )
        action = _match_action(adapter, actions, raw_action)
        game.apply_action(state, action)

    rewards = game.rewards(state) if game.is_terminal(state) else {}
    metrics = game.state_metrics(state) if game.is_terminal(state) else {}
    expected_rewards = {
        int(player): float(value) for player, value in json.loads(record["rewards_json"]).items()
    }
    expected_metrics = (
        json.loads(record.get("state_metrics_json") or "{}")
        if "state_metrics_json" in record
        else {}
    )
    replayed_metrics = json.loads(json.dumps(metrics, sort_keys=True))
    winner = None
    if rewards:
        best = max(rewards.values())
        winners = [player for player, reward in rewards.items() if reward == best]
        winner = winners[0] if len(winners) == 1 else None
    verified = (
        game.is_terminal(state)
        and len(events) == int(record["turns"])
        and rewards == expected_rewards
        and winner == record["winner"]
        and (not expected_metrics or expected_metrics == replayed_metrics)
    )
    return ReplayVerification(match_id, len(events), winner, rewards, verified)


def _match_action(adapter: StrategyGameAdapter, actions: list[Any], raw_action: Any) -> Any:
    for action in actions:
        if adapter.safe_action(action) == raw_action:
            return action
    raise ValueError(f"recorded action is not legal in replay state: {raw_action!r}")


__all__ = ["ReplayVerification", "replay_match"]
