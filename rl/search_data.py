"""Search-generated policy/value data.

The generator records public observations plus root search targets. It is
designed for the RL-from-search path: run a teacher such as AlphaBeta, MCTS,
``belief_alphabeta``, or ``is_puct``; store the policy distribution, root
value, per-action values, tactical tags, and sample weights at each visited
root. Final game outcome is kept only as a fallback when a teacher does not
expose root values.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, cast

from agents.base import Agent
from agents.determinization import wrap_if_imperfect
from agents.tree_search_agent import AlphaBetaAgent
from algorithms.search_result import SearchResult
from engine.game import Game, GameType
from engine.seeds import derive_seed, resolve_seed


@dataclass(frozen=True)
class SearchDataExample:
    """One supervised policy/value training example."""

    game: str
    teacher: str
    player_id: int
    turn: int
    observation: list[float]
    legal_mask: list[int]
    policy_target: list[float]
    value_target: float
    selected_action: int | None
    root_value: float | None = None
    search_nodes: int = 0
    search_simulations: int = 0
    search_elapsed_sec: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    action_values: list[float | None] | None = None
    sample_weight: float = 1.0


@dataclass(frozen=True)
class SearchDataConfig:
    """Configuration for search-data generation."""

    games: int = 1
    max_turns: int = 10_000
    value_temperature: float = 0.25
    seed: int | None = None
    require_belief_for_imperfect: bool = True
    opening_suite: str | None = None
    opening_limit: int | None = None
    random_openings: int = 0
    random_opening_min_plies: int = 0
    random_opening_max_plies: int = 16
    dedupe: bool = False


@dataclass(frozen=True)
class SearchDataSummary:
    """Aggregate generation result."""

    examples: int
    games: int
    skipped_examples: int
    output_path: str | None = None


@dataclass(frozen=True)
class _PendingExample:
    player_id: int
    turn: int
    observation: list[float]
    legal_mask: list[int]
    policy_target: list[float]
    selected_action: int | None
    root_value: float | None
    search_nodes: int
    search_simulations: int
    search_elapsed_sec: float
    metadata: dict[str, Any]
    value_target: float | None = None
    action_values: list[float | None] | None = None
    sample_weight: float = 1.0


@dataclass(frozen=True)
class _StartPosition:
    key: str
    build_state: Callable[[], Any]
    metadata: dict[str, Any]


def generate_search_data(
    game: Game,
    agent_factory: Any,
    *,
    config: SearchDataConfig | None = None,
    output_path: str | Path | None = None,
) -> tuple[list[SearchDataExample], SearchDataSummary]:
    """Generate search-supervised examples.

    ``agent_factory`` may be either a zero-argument factory or a
    ``(player_id) -> Agent`` callable. One teacher instance is created per
    seat so agents with internal state do not leak across players.
    """
    cfg = config or SearchDataConfig()
    master_seed = resolve_seed(cfg.seed)
    cfg = replace(cfg, seed=master_seed)
    rng = random.Random(cfg.seed)
    path = Path(output_path) if output_path is not None else None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")

    examples: list[SearchDataExample] = []
    skipped = 0
    seen: set[str] = set()
    starts = _build_start_positions(game, cfg, rng)
    episode_manifest: list[dict[str, Any]] = []
    teacher_integrity = _teacher_integrity_metadata(game, cfg)

    for start_index, start in enumerate(starts):
        state = start.build_state()
        chance_seed = derive_seed(master_seed, f"search-data.v2.chance.{start_index}")
        agent_seeds = [
            derive_seed(master_seed, f"search-data.v2.agent.{start_index}.{pid}")
            for pid in range(game.num_players)
        ]
        wrapper_seed = derive_seed(master_seed, f"search-data.v2.worlds.{start_index}")
        seed_streams = {
            "chance": chance_seed,
            "agents": agent_seeds,
            "wrappers": [
                derive_seed(wrapper_seed, f"seat.{pid}") for pid in range(game.num_players)
            ],
        }
        episode_manifest.append(
            {"start_key": start.key, **start.metadata, "seed_streams": seed_streams}
        )
        rng = random.Random(chance_seed)
        agents = [
            _build_agent(
                agent_factory,
                pid,
                agent_seeds[pid],
            )
            for pid in range(game.num_players)
        ]
        for teacher in agents:
            if isinstance(teacher, AlphaBetaAgent):
                teacher.exact_root_scores = True
        agents = _prepare_teachers(
            game, agents, cfg.require_belief_for_imperfect, seed=wrapper_seed
        )
        pending: list[_PendingExample] = []
        turns = int(start.metadata.get("plies", 0))

        while not game.is_terminal(state) and turns < cfg.max_turns:
            if game.is_chance_node(state):
                outcomes = game.chance_outcomes(state)
                if not outcomes:
                    break
                game.apply_action(state, _sample_chance(rng, outcomes))
                turns += 1
                continue

            player_id = game.current_player(state)
            agent = agents[player_id]
            observation = list(game.observation_tensor(state, player_id))
            legal_mask = list(game.legal_actions_mask(state))
            action = agent.select_action(game, state)
            if action is None or action not in game.legal_actions(state):
                skipped += 1
                break

            result = _last_search_result(agent)
            encode = game.action_encoder(state)
            selected_action = encode(action)
            target = _targets_from_result(
                game,
                state,
                result,
                legal_mask,
                selected_action,
                cfg.value_temperature,
                encode=encode,
            )
            if target is None:
                skipped += 1
            else:
                target["metadata"]["action_support"] = (
                    {encode(a): score.support_count for a, score in result.action_scores.items()}
                    if result is not None
                    else {}
                )
                pending.append(
                    _PendingExample(
                        player_id=player_id,
                        turn=turns,
                        observation=observation,
                        legal_mask=legal_mask,
                        policy_target=target["policy"],
                        selected_action=selected_action,
                        root_value=(result.root_value if result is not None else None),
                        search_nodes=result.node_count if result is not None else 0,
                        search_simulations=(result.simulation_count if result is not None else 0),
                        search_elapsed_sec=(result.elapsed_sec if result is not None else 0.0),
                        metadata={
                            "rules_version": getattr(game, "rules_version", 1),
                            "observation_version": getattr(game, "observation_version", 1),
                            "action_codec_version": getattr(game, "action_codec_version", 1),
                            "start_index": start_index,
                            "start_key": start.key,
                            "target_generation_version": 3,
                            **(
                                {"board_rules": game.board_rules}
                                if hasattr(game, "board_rules")
                                else {}
                            ),
                            "value_temperature": cfg.value_temperature,
                            "master_seed": cfg.seed,
                            "seed_derivation": "search-data.v2",
                            "seed_streams": seed_streams,
                            **teacher_integrity,
                            **start.metadata,
                            **target["metadata"],
                        },
                        value_target=target["value"],
                        action_values=target["action_values"],
                        sample_weight=target["sample_weight"],
                    )
                )

            game.apply_action(state, action)
            turns += 1

        if not game.is_terminal(state):
            skipped += len(pending)
            continue

        rewards = game.rewards(state)
        terminal_reason = game.terminal_reason(state)
        for item in pending:
            if item.value_target is None and terminal_reason in {
                "max_turns_exceeded",
                "max_game_length",
            }:
                skipped += 1
                continue
            if cfg.dedupe:
                key = _example_identity_key(
                    game_name=game.name,
                    player_id=item.player_id,
                    observation=item.observation,
                    legal_mask=item.legal_mask,
                )
                if key in seen:
                    skipped += 1
                    continue
                seen.add(key)
            example = SearchDataExample(
                game=game.name,
                teacher=agents[item.player_id].label,
                player_id=item.player_id,
                turn=item.turn,
                observation=item.observation,
                legal_mask=item.legal_mask,
                policy_target=item.policy_target,
                value_target=(
                    item.value_target
                    if item.value_target is not None
                    else _reward_to_value(rewards.get(item.player_id, 0.5))
                ),
                selected_action=item.selected_action,
                root_value=item.root_value,
                search_nodes=item.search_nodes,
                search_simulations=item.search_simulations,
                search_elapsed_sec=item.search_elapsed_sec,
                metadata={
                    **item.metadata,
                    "value_source": "search_bootstrap"
                    if item.value_target is not None
                    else "terminal",
                    "terminal_reason": terminal_reason,
                    "value_perspective": "root_player_utility",
                },
                action_values=item.action_values,
                sample_weight=item.sample_weight,
            )
            examples.append(example)
            if path is not None:
                _append_jsonl(path, example)

    summary = SearchDataSummary(
        examples=len(examples),
        games=cfg.games,
        skipped_examples=skipped,
        output_path=str(path) if path is not None else None,
    )
    if path is not None:
        Path(f"{path}.generation.json").write_text(
            json.dumps(
                {
                    "schema": "search-data-generation.v2",
                    "dataset_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "game": game.name,
                    "rules_version": getattr(game, "rules_version", 1),
                    "config": asdict(cfg),
                    "episodes": episode_manifest,
                    "summary": asdict(summary),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return examples, summary


def _build_start_positions(
    game: Game,
    cfg: SearchDataConfig,
    rng: random.Random,
) -> list[_StartPosition]:
    master_seed = cfg.seed if cfg.seed is not None else rng.getrandbits(32)
    starts: list[_StartPosition] = []

    if cfg.opening_suite is not None:
        from games.four_in_a_row.game import FourInARowGame

        if not isinstance(game, FourInARowGame):
            raise ValueError("opening_suite is currently implemented for 4 in a Row only")
        from games.four_in_a_row.openings import get_opening_suite

        openings = list(get_opening_suite(cfg.opening_suite))
        if cfg.opening_limit is not None:
            if cfg.opening_limit < 1:
                raise ValueError("opening_limit must be >= 1")
            openings = openings[: cfg.opening_limit]
        for opening in openings:
            starts.append(
                _StartPosition(
                    key=opening.key,
                    build_state=partial(opening.build_state, game),
                    metadata={
                        "source": "opening_suite",
                        "opening_suite": cfg.opening_suite,
                        "opening": opening.key,
                        "opening_moves": list(opening.moves),
                        "plies": len(opening.moves),
                    },
                )
            )

    if cfg.random_openings > 0:
        if cfg.random_opening_max_plies < cfg.random_opening_min_plies:
            raise ValueError("random_opening_max_plies must be >= min plies")
        for idx in range(cfg.random_openings):
            deal_seed = derive_seed(master_seed, f"search-data.v2.opening.{idx}")
            moves = _random_prefix_moves(
                game,
                rng,
                deal_seed=deal_seed,
                min_plies=cfg.random_opening_min_plies,
                max_plies=cfg.random_opening_max_plies,
            )
            starts.append(
                _StartPosition(
                    key=f"random_{idx:06d}",
                    build_state=partial(_state_after_moves, game, moves, deal_seed),
                    metadata={
                        "source": "random_opening",
                        "episode_seed": deal_seed,
                        "opening_codec": "decision_id_or_chance_index.v1",
                        "opening": f"random_{idx:06d}",
                        "opening_moves": list(moves),
                        "plies": len(moves),
                    },
                )
            )

    if not starts:
        return [
            _StartPosition(
                key=f"game_{idx:06d}",
                build_state=partial(
                    game.initial_state_for_seed,
                    derive_seed(master_seed, f"search-data.v2.deal.{idx}"),
                ),
                metadata={
                    "source": "initial",
                    "game_index": idx,
                    "episode_seed": derive_seed(master_seed, f"search-data.v2.deal.{idx}"),
                    "plies": 0,
                },
            )
            for idx in range(cfg.games)
        ]

    if cfg.games <= 1:
        return starts

    repeated: list[_StartPosition] = []
    for repeat in range(cfg.games):
        for start in starts:
            repeated.append(
                _StartPosition(
                    key=f"{start.key}_rep{repeat:03d}",
                    build_state=start.build_state,
                    metadata={**start.metadata, "repeat": repeat},
                )
            )
    return repeated


def _random_prefix_moves(
    game: Game,
    rng: random.Random,
    *,
    deal_seed: int,
    min_plies: int,
    max_plies: int,
) -> tuple[Any, ...]:
    for _ in range(200):
        state = game.initial_state_for_seed(deal_seed)
        moves: list[Any] = []
        target = rng.randint(max(0, min_plies), max(0, max_plies))
        while len(moves) < target and not game.is_terminal(state):
            encoded: int | dict[str, int]
            if game.is_chance_node(state):
                outcomes = game.chance_outcomes(state)
                if not outcomes:
                    break
                action = _sample_chance(rng, outcomes)
                encoded = {
                    "chance_index": next(i for i, (a, _) in enumerate(outcomes) if a == action)
                }
            else:
                legal = game.legal_actions(state)
                if not legal:
                    break
                action = rng.choice(legal)
                encoded = game.action_to_int(state, action)
            game.apply_action(state, action)
            moves.append(encoded)
        if len(moves) >= min_plies and not game.is_terminal(state):
            return tuple(moves)
    return tuple()


def _state_after_moves(game: Game, moves: tuple[Any, ...], deal_seed: int) -> Any:
    state = game.initial_state_for_seed(deal_seed)
    for encoded in moves:
        action = (
            game.chance_outcomes(state)[encoded["chance_index"]][0]
            if isinstance(encoded, dict)
            else game.int_to_action(state, encoded)
        )
        game.apply_action(state, action)
    return state


def _build_agent(agent_factory: Any, player_id: int, seed: int | None = None) -> Agent:
    # Bind before calling so a constructor TypeError is never retried or hidden.
    signature = inspect.signature(agent_factory)
    try:
        signature.bind(player_id, seed=seed)
    except TypeError:
        pass
    else:
        return cast(Agent, agent_factory(player_id, seed=seed))
    try:
        signature.bind(player_id)
    except TypeError:
        signature.bind()
        agent = agent_factory()
    else:
        agent = agent_factory(player_id)
    # Some tests use light duck-typed agents; keep the runtime error
    # explicit rather than failing later on an unrelated attribute.
    if not isinstance(agent, Agent) and not hasattr(agent, "select_action"):
        raise TypeError("agent_factory must return an Agent-like object")
    return cast(Agent, agent)


def _prepare_teachers(
    game: Game,
    agents: list[Agent],
    require_belief_for_imperfect: bool,
    *,
    seed: int | None = None,
) -> list[Agent]:
    if GameType.IMPERFECT_INFORMATION not in game.game_type:
        return agents
    safe_agents: list[Agent] = []
    for pid, agent in enumerate(agents):
        if agent.handles_imperfect_information:
            safe_agents.append(agent)
            continue
        if require_belief_for_imperfect:
            raise ValueError(
                "Search-data generation for imperfect-information games requires "
                "a belief-aware teacher such as belief_alphabeta or is_puct. "
                "Set require_belief_for_imperfect=False only for explicit "
                "baseline experiments."
            )
        wrapped = wrap_if_imperfect(
            agent,
            game,
            num_worlds=1,
            seed=derive_seed(seed, f"seat.{pid}") if seed is not None else None,
        )
        if not wrapped.handles_imperfect_information:
            raise ValueError("Unable to wrap imperfect-information teacher safely")
        safe_agents.append(wrapped)
    return safe_agents


def _teacher_integrity_metadata(game: Game, cfg: SearchDataConfig) -> dict[str, Any]:
    imperfect = GameType.IMPERFECT_INFORMATION in game.game_type
    unsafe_allowed = imperfect and not cfg.require_belief_for_imperfect
    return {
        "teacher_imperfect_information_game": imperfect,
        "teacher_requires_belief_for_imperfect": cfg.require_belief_for_imperfect,
        "teacher_non_belief_allowed": unsafe_allowed,
        "teacher_label_integrity": (
            "diagnostic_pimc_k1_non_belief_allowed"
            if unsafe_allowed
            else "belief_required_or_perfect_information"
        ),
    }


def _last_search_result(agent: Agent) -> SearchResult | None:
    stats = agent.last_search_stats()
    if stats is None:
        return None
    result = stats.extra.get("search_result")
    return result if isinstance(result, SearchResult) else None


def _targets_from_result(
    game: Game,
    state: Any,
    result: SearchResult | None,
    legal_mask: list[int],
    selected_action: int | None,
    temperature: float,
    *,
    encode: Callable[[Any], int] | None = None,
) -> dict[str, Any] | None:
    if result is not None and result.metadata.get("root_scores_complete") is False:
        return None
    if result is not None and any(
        score.bound in {"lower", "upper"} for score in result.action_scores.values()
    ):
        return None
    size = len(legal_mask)
    policy = [0.0] * size
    if not any(legal_mask):
        return None

    if result is None or not result.action_scores:
        if selected_action is None:
            return None
        policy[selected_action] = 1.0
        return {
            "policy": policy,
            "value": None,
            "action_values": None,
            "metadata": {
                "target_source": "selected_action",
                "tags": _state_tags(game, state, None),
            },
            "sample_weight": _sample_weight_for_state(game, state, [None] * size),
        }

    legal_scores = []
    action_values: list[float | None] = [None] * size
    has_visits = any(score.visits > 0 for score in result.action_scores.values())
    if encode is None:
        encode = game.action_encoder(state)
    for action, score in result.action_scores.items():
        action_id = encode(action)
        if action_id >= size or legal_mask[action_id] != 1:
            continue
        if score.value is not None and math.isfinite(float(score.value)):
            action_values[action_id] = _search_value_to_training_value(
                float(score.value),
                result,
            )
        raw = float(score.visits) if has_visits else action_values[action_id]
        if raw is None or not math.isfinite(raw):
            continue
        legal_scores.append((action_id, raw))

    if not legal_scores:
        if selected_action is None:
            return None
        policy[selected_action] = 1.0
        return {
            "policy": policy,
            "value": _root_training_value(result),
            "action_values": action_values,
            "metadata": {
                "target_source": "selected_action",
                "tags": _state_tags(game, state, action_values),
            },
            "sample_weight": _sample_weight_for_state(game, state, action_values),
        }

    if has_visits:
        total = sum(max(0.0, score) for _, score in legal_scores)
        if total > 0.0:
            for action_id, visits in legal_scores:
                policy[action_id] = max(0.0, visits) / total
            return {
                "policy": policy,
                "value": _root_training_value(result),
                "action_values": action_values,
                "metadata": {
                    "target_source": result.metadata.get("policy_semantics", "visits")
                    if result.metadata.get("algo") == "pimc"
                    else "visits",
                    "tags": _state_tags(game, state, action_values),
                },
                "sample_weight": _sample_weight_for_state(game, state, action_values),
            }

    temp = max(temperature, 1e-6)
    shift = max(score for _, score in legal_scores)
    weights = [(action_id, math.exp((score - shift) / temp)) for action_id, score in legal_scores]
    total = sum(weight for _, weight in weights)
    if total <= 0.0:
        return None
    for action_id, weight in weights:
        policy[action_id] = weight / total
    return {
        "policy": policy,
        "value": _root_training_value(result),
        "action_values": action_values,
        "metadata": {
            "target_source": "action_values",
            "tags": _state_tags(game, state, action_values),
        },
        "sample_weight": _sample_weight_for_state(game, state, action_values),
    }


def _root_training_value(result: SearchResult | None) -> float | None:
    if result is None or result.root_value is None:
        return None
    return _search_value_to_training_value(float(result.root_value), result)


def _search_value_to_training_value(value: float, result: SearchResult) -> float:
    value_domain = str(result.metadata.get("value_domain", ""))
    if value_domain == "reward":
        value = 2.0 * value - 1.0
    return max(-1.0, min(1.0, value))


def _sample_weight_for_state(
    game: Game,
    state: Any,
    action_values: list[float | None],
) -> float:
    if game.name != "4 in a Row":
        return 1.0
    legal = game.legal_actions(state)
    if game.forced_action(state, game.current_player(state), legal) is not None:
        return 4.0
    unsafe = _four_in_a_row_unsafe_actions(game, state, legal)
    if unsafe:
        return 2.0
    finite_values = [v for v in action_values if v is not None]
    if finite_values and max(finite_values) - min(finite_values) >= 0.75:
        return 1.5
    return 1.0


def _state_tags(
    game: Game,
    state: Any,
    action_values: list[float | None] | None,
) -> list[str]:
    tags: list[str] = []
    if game.name != "4 in a Row":
        return tags
    legal = game.legal_actions(state)
    if game.forced_action(state, game.current_player(state), legal) is not None:
        tags.append("tactical")
    if _four_in_a_row_unsafe_actions(game, state, legal):
        tags.append("hard_negative")
    finite_values = [v for v in (action_values or []) if v is not None]
    if finite_values and max(finite_values) - min(finite_values) >= 0.75:
        tags.append("value_spread")
    return tags


def _four_in_a_row_unsafe_actions(
    game: Game,
    state: Any,
    legal: list[Any],
) -> set[Any]:
    unsafe: set[Any] = set()
    for action in legal:
        undo = game.apply_action(state, action)
        try:
            if (
                not game.is_terminal(state)
                and game.forced_action(
                    state,
                    game.current_player(state),
                    game.legal_actions(state),
                )
                is not None
            ):
                unsafe.add(action)
        finally:
            game.undo_action(state, undo)
    return unsafe


def _example_identity_key(
    *,
    game_name: str,
    player_id: int,
    observation: list[float],
    legal_mask: list[int],
) -> str:
    payload = {
        "game": game_name,
        "player_id": player_id,
        "observation": observation,
        "legal_mask": legal_mask,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _reward_to_value(reward: float) -> float:
    return max(-1.0, min(1.0, 2.0 * reward - 1.0))


def _sample_chance(
    rng: random.Random,
    outcomes: list[tuple[Any, float]],
) -> Any:
    roll = rng.random()
    cumulative = 0.0
    for action, prob in outcomes:
        cumulative += prob
        if roll <= cumulative:
            return action
    return outcomes[-1][0]


def _append_jsonl(path: Path, example: SearchDataExample) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(example), separators=(",", ":")) + "\n")


def read_search_data(path: str | Path) -> list[SearchDataExample]:
    """Load examples written by :func:`generate_search_data`."""
    examples: list[SearchDataExample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for row_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if "sample_weight" not in raw:
                raw["sample_weight"] = 1.0
            if "action_values" not in raw:
                raw["action_values"] = None
            example = SearchDataExample(**raw)
            from rl.target_validation import validate_example

            try:
                validate_example(example)
            except ValueError as exc:
                raise ValueError(f"{path} row {row_number}: {exc}") from exc
            examples.append(example)
    return examples
