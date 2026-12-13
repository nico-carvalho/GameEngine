"""Opt-in local Solitaire decision timing and one pre-search replay fixture.

Fixtures contain hidden cards and RNG state. They are local diagnostic files,
never browser payloads or scorecards. No object deserialization is used.
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from agents.base import Agent, SearchStats
from agents.determinization import DeterminizationWrapper, wrap_if_imperfect
from engine.game import Game
from experiments.search_benchmarking import (
    MATRIX_PROFILES,
    SearchBenchmarkProfile,
    build_search_benchmark_agent,
    collect_benchmark_provenance,
    resolved_agent_settings,
    serializable_search_stats,
    serialize_search_stats,
)
from games.solitaire.cards import card_from_id
from games.solitaire.game import SolitaireGame
from games.solitaire.state import SolitaireAction, SolitaireState, TableauCard


def _tuples(value: Any) -> Any:
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value


def state_payload(state: SolitaireState) -> dict[str, Any]:
    return {
        "rules_variant": state.rules_variant,
        "position": state.to_tuple(),
        "seen_positions": list(state.seen_positions.items()),
        "seen_public_positions": list(state.seen_public_positions.items()),
    }


def restore_state(payload: dict[str, Any], *, rules_variant: str | None = None) -> SolitaireState:
    variant = payload.get("rules_variant", rules_variant)
    if variant not in {"classic_klondike", "legacy_any_rank"}:
        raise ValueError("Unknown Solitaire rules; specify an explicit rules_variant")
    if rules_variant is not None and rules_variant != variant:
        raise ValueError("Solitaire fixture rules mismatch")
    tableau, stock, waste, foundations, turn, known, lost = payload["position"]
    return SolitaireState(
        tableau=[[TableauCard(card_from_id(card), up) for card, up in col] for col in tableau],
        stock=[card_from_id(card) for card in stock],
        waste=[card_from_id(card) for card in waste],
        foundations={suit: [card_from_id(card) for card in pile] for suit, pile in foundations},
        turn=turn,
        stock_order_known=known,
        lost_reason=lost,
        rules_variant=variant,
        seen_positions={_tuples(key): count for key, count in payload["seen_positions"]},
        seen_public_positions={
            _tuples(key): count for key, count in payload["seen_public_positions"]
        },
    )


def _digest(state: SolitaireState, *, include_rules: bool = True) -> str:
    payload = state_payload(state)
    if not include_rules:
        payload.pop("rules_variant")
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _agent(
    game: SolitaireGame, seed: int, worlds: int, profile: SearchBenchmarkProfile
) -> tuple[Agent, DeterminizationWrapper]:
    inner = build_search_benchmark_agent("alphabeta", game=game, profile=profile, seed=seed)
    agent = wrap_if_imperfect(inner, game, num_worlds=worlds, seed=seed)
    assert isinstance(agent, DeterminizationWrapper)
    return inner, agent


def summarize_decisions(events: list[dict[str, Any]], total_sec: float) -> dict[str, Any]:
    completed = [event for event in events if event["event"] == "finish"]
    censored = [event for event in events if event["event"] == "unfinished"]
    censored_sec = sum(event["elapsed_sec"] for event in censored)
    times = sorted(event["elapsed_sec"] for event in completed)
    searches = [search for event in completed for search in event["inner_searches"]]
    return {
        "decision_count": len(times),
        "total_sec": total_sec,
        "decision_total_sec": sum(times),
        "unfinished_decision_count": len(censored),
        "unfinished_decision_sec": censored_sec,
        "overhead_sec": max(0.0, total_sec - sum(times) - censored_sec),
        "mean_ms": statistics.mean(times) * 1000 if times else None,
        "p95_ms": times[min(int(len(times) * 0.95), len(times) - 1)] * 1000 if times else None,
        "max_ms": max(times) * 1000 if times else None,
        "slowest_decision_fraction": max(times) / sum(times) if times and sum(times) else None,
        "inner_search_count": len(searches),
        "timeout_count": sum(bool(s.get("extra", {}).get("timed_out")) for s in searches),
        "fallback_count": sum(s.get("fallback_without_root_score", False) for s in searches),
        "zero_completed_depth_count": sum(
            s.get("extra", {}).get("completed_depth") == 0 for s in searches
        ),
        "completed_depth_counts": {
            str(depth): sum(s.get("extra", {}).get("completed_depth") == depth for s in searches)
            for depth in sorted({s.get("extra", {}).get("completed_depth", 0) for s in searches})
        },
    }


def diagnose_solitaire(
    *,
    output_dir: Path,
    seed: int,
    pimc_worlds: int = 1,
    alphabeta_time_limit_sec: float | None = None,
    max_decisions: int = 1000,
    max_run_sec: float = 120.0,
    capture_turn: int | None = None,
    rules_variant: str = "classic_klondike",
) -> dict[str, Any]:
    """One deal; run cap is checked BETWEEN decisions, never a hard deadline."""
    import math

    if pimc_worlds < 1 or max_decisions < 1 or not math.isfinite(max_run_sec) or max_run_sec <= 0:
        raise ValueError("worlds, decisions and max_run_sec must be positive and finite")
    if capture_turn is not None and capture_turn < 0:
        raise ValueError("capture_turn must be nonnegative")
    profile = replace(MATRIX_PROFILES["default"], alphabeta_time_limit_sec=alphabeta_time_limit_sec)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Refuse to replace an earlier diagnostic, including an interrupted one.
    log = (output_dir / "decisions.jsonl").open("x", encoding="utf-8")
    game = SolitaireGame(seed=seed, rules_variant=rules_variant)
    state = game.initial_state()
    inner, agent = _agent(game, seed, pimc_worlds, profile)
    agent.reset()
    provenance = collect_benchmark_provenance()
    effective = resolved_agent_settings(agent, game, pimc_worlds=pimc_worlds)
    search_stats: list[SearchStats | None] = []
    original_select = inner.select_action

    def record_search(g: Game, s: Any) -> Any:
        action = original_select(g, s)
        search_stats.append(inner.last_search_stats())
        return action

    # Local timing instrumentation; restore the original bound method in finally.
    inner.select_action = record_search  # type: ignore[method-assign, assignment]
    events: list[dict[str, Any]] = []
    actions: list[Any] = []
    started = time.perf_counter()
    status, error = "incomplete", None
    pending_started = None

    def write(event: dict[str, Any]) -> None:
        events.append(event)
        log.write(json.dumps(event, allow_nan=False) + "\n")
        log.flush()

    try:
        write(
            {
                "event": "run_start",
                "seed": seed,
                "profile": asdict(profile),
                "effective": effective,
                "provenance": provenance,
                "max_decisions": max_decisions,
                "max_run_sec": max_run_sec,
                "capture_turn": capture_turn,
                "hidden_local_diagnostic": True,
            }
        )
        while not game.is_terminal(state):
            if len(actions) >= max_decisions:
                status = "decision_cutoff"
                break
            if time.perf_counter() - started >= max_run_sec:
                status = "run_time_cutoff_between_decisions"
                break
            if state.turn == capture_turn:
                sampler = random.Random()
                sampler.setstate(agent._rng.getstate())
                fixture = {
                    "schema": "solitaire-decision-v2",
                    "hidden_local_diagnostic": True,
                    "seed": seed,
                    "turn": state.turn,
                    "player_id": 0,
                    "profile": asdict(profile),
                    "pimc_worlds": pimc_worlds,
                    "sampler_rng": agent._rng.getstate(),
                    "state": state_payload(state),
                    "prefix_actions": actions,
                    "chance_transitions": [],
                    "sampled_world_sha256": [
                        _digest(game.sample_determinization(state, 0, sampler))
                        for _ in range(pimc_worlds)
                    ]
                    if len(game.legal_actions(state)) > 1
                    else [],
                    "cache_reuse": "AlphaBeta has per-call transpositions; no persistent search tree; process-wide Solitaire helper LRU is not captured",
                    "provenance": provenance,
                    "effective": effective,
                }
                (output_dir / "checkpoint.json").write_text(json.dumps(fixture), encoding="utf-8")
            search_stats.clear()
            write({"event": "start", "turn": state.turn, "player_id": 0})
            before = time.perf_counter()
            pending_started = before
            action = agent.select_action(game, state)
            elapsed = time.perf_counter() - before
            pending_started = None
            # All disk writes/JSON conversion are outside the search timer.
            stats = []
            for index, stat in enumerate(search_stats):
                result = stat.extra.get("search_result") if stat is not None else None
                stats.append(
                    {
                        "world_index": index,
                        "fallback_without_root_score": bool(
                            result is not None and not result.action_scores
                        ),
                        **serialize_search_stats(stat),
                    }
                )
            write(
                {
                    "event": "finish",
                    "turn": state.turn,
                    "elapsed_sec": elapsed,
                    "action": asdict(action),
                    "inner_searches": stats,
                }
            )
            if action not in game.legal_actions(state):
                raise ValueError("diagnostic agent selected an illegal action")
            actions.append(asdict(action))
            game.apply_action(state, action)
        else:
            status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as exc:
        status, error = "error", repr(exc)
    finally:
        inner.select_action = original_select  # type: ignore[method-assign]
        if pending_started is not None:
            write(
                {
                    "event": "unfinished",
                    "turn": state.turn,
                    "elapsed_sec": time.perf_counter() - pending_started,
                    "status": status,
                    "latency_is_censored": True,
                }
            )
        summary = {
            "schema": "solitaire-diagnostic-v1",
            "status": status,
            "error": error,
            "seed": seed,
            "turn": state.turn,
            "effective": effective,
            "reward": game.rewards(state).get(0) if status == "completed" else None,
            "terminal_reason": game.terminal_reason(state) if status == "completed" else None,
            "foundation_count": state.foundation_count,
            **summarize_decisions(events, time.perf_counter() - started),
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
        )
        log.close()
    return summary


def replay_decision(
    path: Path, *, time_limit_sec: float | None = None, rules_variant: str | None = None
) -> dict[str, Any]:
    """Replay as fixed work by default; a supplied deadline is a separate timed probe."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") not in {"solitaire-decision-v1", "solitaire-decision-v2"}:
        raise ValueError("unsupported Solitaire fixture")
    state = restore_state(payload["state"], rules_variant=rules_variant)
    game = SolitaireGame(seed=payload["seed"], rules_variant=state.rules_variant)
    include_rules = payload["schema"] == "solitaire-decision-v2"
    rebuilt = game.initial_state()
    for raw in payload["prefix_actions"]:
        game.apply_action(rebuilt, SolitaireAction(**raw))
    if _digest(rebuilt, include_rules=include_rules) != _digest(state, include_rules=include_rules):
        raise ValueError("fixture prefix does not reconstruct captured state/history")
    profile = replace(
        SearchBenchmarkProfile(**payload["profile"]), alphabeta_time_limit_sec=time_limit_sec
    )
    inner, agent = _agent(game, payload["seed"], payload["pimc_worlds"], profile)
    agent._rng.setstate(_tuples(payload["sampler_rng"]))
    sampler = random.Random()
    sampler.setstate(agent._rng.getstate())
    sampled = (
        [
            _digest(game.sample_determinization(state, 0, sampler), include_rules=include_rules)
            for _ in range(payload["pimc_worlds"])
        ]
        if len(game.legal_actions(state)) > 1
        else []
    )
    if sampled != payload["sampled_world_sha256"]:
        raise ValueError("sampled worlds differ from capture")
    before = _digest(state)
    action = agent.select_action(game, state)
    if _digest(state) != before or action not in game.legal_actions(state):
        raise ValueError("replay legality/restoration failure")
    current_provenance = collect_benchmark_provenance()
    return {
        "action": asdict(action),
        "state_restored": True,
        "provenance": current_provenance,
        "source_matches_capture": current_provenance["source_sha256"]
        == payload["provenance"]["source_sha256"],
        "effective": resolved_agent_settings(agent, game, pimc_worlds=payload["pimc_worlds"]),
        "cache_context": "process helper caches not restored; replay timing is a separate measurement",
        "sampled_worlds_match": True,
        "turn": state.turn,
        "fixed_work": time_limit_sec is None,
        "last_inner_search": serializable_search_stats(inner),
    }
