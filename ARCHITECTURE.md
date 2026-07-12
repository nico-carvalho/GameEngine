# Architecture

This is a compact map of the engine. Historical rationale is archived under
`docs/archive/`.

## System Layers

| Layer | Path | Responsibility |
|---|---|---|
| Engine | `engine/` | Generic game contract, environment, typed errors, parallel match helpers. |
| Games | `games/` | Rules, state mutation, observations, heuristics, search hooks. |
| Agents | `agents/` | `select_action(game, state)` implementations and wrappers. |
| Algorithms | `algorithms/` | AlphaBeta/Minimax, MCTS, evolutionary optimization, shared search results. |
| Experiments | `experiments/` | Match runner, scoring, tournaments, paired benchmarks, profiling utilities. |
| RL | `rl/` | 4IR data conversion, CNN models, training, checkpoint loading, scoring. |
| CLI | `cli/` | User-facing commands around the engine. |
| Interface | `interface/` | Browser UI, WebSocket game sessions, renderer adapters. |

Agent construction is routed through `agents.defaults`. Model lifecycle,
compatibility, and experimental/diagnostic status are defined once in
`agents.model_catalog` and projected into scoring and interface manifests.
Every stochastic factory accepts a per-match seed.

## Match Flow

```text
CLI/UI/experiment
  -> make game
  -> make agents
  -> wrap imperfect-information agents with determinization
  -> Environment.run()
  -> agent.select_action(game, state)
  -> game.apply_action(...)
  -> terminal rewards or typed error
```

The environment owns strictness, turn limits, chance resolution, and match
result bookkeeping. It resets agents at match start so tree/state caches do not
leak across games. Algorithms do not mutate global state; they use
`apply_action` / `undo_action` on the provided state.

## Game Contract

Every game implements:

```python
initial_state()
current_player(state)
legal_actions(state)
apply_action(state, action)
undo_action(state, undo_token)
is_terminal(state)
rewards(state)
clone_state(state)
heuristic(state, player_id)
```

Games also expose generic hooks used by search and RL:

```python
observation(state, player_id)
observation_tensor(state, player_id)
num_distinct_actions
action_to_int(state, action)
legal_actions_mask(state)
is_chance_node(state)
chance_outcomes(state)
sample_chance_action(state, rng)
legal_actions_rollout(state)
move_ordering(state, actions)
heuristic_fast(state, player_id)
search_leaf_rewards(state)
default_rollout_policy()
policy_priors(state, player_id, actions)
forced_action(state, player_id, legal_actions)
search_actions(state, player_id, legal_actions)
recommended_mcts_truncation()
mcts_rollout_extension(state, base_depth)
recommended_progressive_widening()
recommended_maxn_beam_width()
state_key(state)
tree_reuse_key(state)
transposition_action_to_canonical(state, action)
transposition_action_from_canonical(state, action)
search_action_equivalence_key(state, player_id, action)
information_state_key(state, player_id)
sample_determinization(state, player_id, rng)
```

Default hook implementations are safe. Games override only the hooks they can
support correctly.

Generic rules agents search the full `legal_actions` set. Game-specific move
pruning must live in explicit action-policy modes/profiles, not in hidden game
hooks.

## Action Policy Boundary

Agents and search code should not call game-specific policy hooks directly.
Use `engine.action_policy.select_actions`, which separates four meanings:

- `rules`: exactly `game.legal_actions(state)`.
- `filtered`: full legal actions modulo exact future-equivalence classes.
- `guarded`: the same exact equivalence reduction plus optional `forced_action`.
- `pruned`: explicit search subset from `game.search_actions`, validated as a
  legal subset with fallback to full legal actions if empty.

This keeps rules and tactical shortcuts distinct.
Exact equivalence is not heuristic pruning: one representative is retained only
when the game supplies an equal-future key. Human/rules mode remains untouched.
`forced_action` is a root shortcut/guard, not a legal-action rule. It is useful
for tactical agents and diagnostics, but pure training and promotion should use
unforced search policies unless the guarded behavior is explicitly part of the
experiment label.
Solitaire UI AlphaBeta/MCTS use `rules` mode. Its UI heuristic and GA tuning
candidates both use `guarded`, which is full-legal for Solitaire because the
game does not expose `forced_action`. Solitaire's recommended AlphaBeta depth
is 2 for interactive/search-profile construction. `pruned` Solitaire search
actions remain available for explicit benchmark/experiment profiles.

## Agent Contract

All agents implement:

```python
select_action(game, state)
```

Search agents may also expose:

```python
last_search_stats()
```

`SearchStats` carries elapsed time, iteration count, root value, principal
variation, and algorithm-specific extras.

Search metadata is normalized through a shared helper while preserving
algorithm-specific legacy fields. Canonical keys include `algo`,
`selector_mode`, `forced_action`, `single_legal_action`, `tree_reuse`,
`tree_reuse_enabled`, `chance_outcome_mode`, `rollout_truncation_depth`,
`effective_rollout_truncation_depth`, `leaf_value_source`, `node_count`,
`depth`, `max_depth`, `completed_depth`, and `timed_out`.

## Search Result Contract

Search algorithms can return `SearchResult` with:

- `chosen_action`
- `action_scores`
- `root_value`
- `node_count`
- `simulation_count`
- `elapsed_sec`
- metadata

RL search-data generation consumes this structure for root values and
per-action targets.

## Imperfect Information

Rule: non-human agents playing imperfect-information games must be wrapped by
determinization before calling `select_action`.

The wrapper samples legal public-information worlds through
`sample_determinization`. The inner agent never receives the true hidden state.

This is required for Schotten Totten, Odin, and Solitaire.

## RL Architecture

Current RL is 4IR-only.

Data path:

```text
teacher search result
  -> SearchDataExample JSONL
  -> prepare_rl_dataset (+ rl.provenance sidecar)
  -> TrainingExample tensors
  -> four_in_a_row_cnn trainer
  -> checkpoint best.pt/latest.pt
  -> score_rl_checkpoint hard gates + provenance check
```

RL components remain available to training/checkpoint workflows, but RL and
diagnostic hybrids are not part of the generic public model registry.

RL provenance helpers live in `rl.provenance`. They own sidecar paths, dataset
SHA-256 calculation, schema checks, promotion-safe validation, and sidecar
writing for prepared and transformed datasets.

## Benchmark Architecture

Use `experiments.match_runner.run_match` for all match execution. It centralizes
determinization, strictness, and environment construction.

Legacy benchmark, tournament, and parallel runners route through this fair path
with seeded strict defaults. Lenient mode is explicit.

Benchmark and search-matrix W/D/L/reward/latency aggregation share thin metrics
helpers so legacy CLIs keep their output shape while using one calculation
path. Direct `Benchmark` and `Tournament` APIs prefer factories internally, but
instance-based compatibility is retained and recorded in integrity metadata
when agent instances are reused.

Use `experiments.scoring` for fast general agent scorecards:

- Modular scoring surface: typed scorecards, suite/case generation, agent
  adapters, aggregation, and match execution are separated.
- Candidate-vs-opponent cases with the candidate rotated through every seat
  for the selected game player count.
- Generic scoring cases can provide prepared initial states without teaching
  the runner game-specific opening objects.
- Strength metrics: W/D/L, average reward, average rank, and top-reward rate.
- Latency metrics: average and p95 decision time.
- Reliability gates: clean-game rate and abort reasons.
- Integrity metadata: wrapping, strictness, profile, diagnostics, and promotion
  eligibility.
- Optional speed gates per scoring suite.
- Opening-suite repeats use `games_per_opponent` as repeats per fixed case.
- Single-player games are scored directly: reward `> 0` is a win, reward `0`
  and turn-cap exhaustion are losses. They are not paired against a dummy
  opponent and zero reward is not a draw.

Use `experiments.search_benchmark_runner` for legacy/search-specific matrices:

- Random-vs-model matrix cells.
- Paired, seat-swapped model-vs-model cells.
- Single-player cells run each model independently on shared seeded deals.
- Fixed 4IR opening suites.
- Shared pair seeds.
- Diagnostic PIMC wrappers such as `alphabeta_pimc_diagnostic` and
  `mcts_pimc_diagnostic` on imperfect-information games. These require
  `--include-diagnostics` and are non-promotion-eligible.

## Adding a Game

1. Implement mutable state with exact apply/undo.
2. Implement the generic game contract.
3. Add observation and action encoding.
4. Add heuristic and fast search hooks only when valid.
5. Add no-hidden-information handling if the game has secrets.
6. Register the game in the registry/factories.
7. Add undo, legal-action, observation, and benchmark smoke tests.

## Adding an Agent

1. Subclass `Agent`.
2. Implement `select_action(game, state)`.
3. Keep hidden-information safety outside the agent by relying on the wrapper.
4. Register the key in `agents/defaults.py` and any UI/benchmark registry only
   after the behavior is validated.

## Current Design Constraints

- No agent should rely on per-game private state unless the game exposes it as
  public information.
- Search hooks must stay generic and optional.
- Benchmarks should be paired and reproducible.
- General scoring must keep strength and latency separate rather than hiding
  them behind one opaque score.
- General scoring should add game-specific cases through `ScoringCase`
  factories, not by branching in the match runner.
- RL promotion must use pure `rl`, not guarded hybrids.
