# Architecture

The game implementations own the rules. Match runners, browser sessions and
search algorithms call the same game API. The [documentation index](docs/README.md)
links to the individual workflows.

## System Layers

| Layer | Path | Responsibility |
|---|---|---|
| Engine | `engine/` | Generic game contract, environment, typed errors, parallel match helpers. |
| Games | `games/` | Rules, state mutation, observations, heuristics, search hooks. |
| Agents | `agents/` | `select_action(game, state)` implementations and wrappers. |
| Algorithms | `algorithms/` | AlphaBeta/Minimax, MCTS, evolutionary optimization, shared search results. |
| Experiments | `experiments/` | Match runner, scoring, tournaments, paired benchmarks, profiling utilities. |
| RL | `rl/` | Dataset preparation, Four-in-a-Row CNN and Schotten Totten MLP training, checkpoint evaluation. |
| CLI | `cli/` | User-facing commands around the engine. |
| Interface | `interface/` | Browser UI, WebSocket game sessions, renderer adapters. |
| Strategy | `strategy/` | Decision evidence, paired interventions, bias audits, claims, and Strategy Atlas data. |

Agent construction is routed through `agents.defaults`. Model lifecycle,
compatibility, and experimental/diagnostic status are defined once in
`agents.model_catalog` and projected into scoring and interface manifests.
Every stochastic factory accepts a per-match seed.

## Match Flow

```text
CLI match or experiment
  -> make game
  -> make agents
  -> wrap imperfect-information agents with determinization
  -> Environment.run()
  -> agent.select_action(game, state)
  -> game.apply_action(...)
  -> terminal rewards or typed error
```

`Environment.run()` handles strictness, turn limits, chance resolution and
match results. It resets agents at the start of each match. Search uses
`apply_action` and `undo_action` to explore a position.

Browser games use [GameSession](interface/game_session.py) instead of running
a whole match at once. The session accepts human input, advances AI and chance
turns, and publishes a view for each connected client. See the [interface guide](INTERFACE.md)
for ownership and Undo behavior.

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

This is required for Schotten Totten, Odin, Solitaire and Kingdomino's hidden
future stack/removed tiles. Public boards and current drafts remain visible.

## RL Architecture

4IR is the primary policy/value learning workflow. Schotten Totten also has a
game-specific MLP learner. Generic self-play for games without a parameter
learner is explicitly a collection/demo workflow.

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

## Strategy Analysis Architecture

`Environment` accepts an optional read-only `MatchObserver`. It passes cloned
states, legal actions, timings, and `SearchStats`; normal games and scoring APIs
remain unchanged. `strategy.DecisionObserver` converts those callbacks into
actor-safe, JSON-stable evidence.

Each `StrategyRunner` executes homogeneous and rotated mixed-model lineups,
reuses seeds/deals for forced opening/response arms, and writes one schema-v6 SQLite
artifact. Deterministic logical match IDs allow failed runs to resume while a
completed artifact is immutable. DB, manifest, and aggregate hashes are
verified together, and recorded matches can be reconstructed exactly. Primary
outcomes use explicit win share (`1` for a unique win, `0.5` for an unresolved
draw, and `0` for a loss); raw game scores and margins are stored separately as
secondary diagnostics rather than being presented as win probabilities.

Adapters own game-specific spatial canonicalization and action tags. Analysis
then produces observed, equally weighted model/profile and seed-block,
paired causal, and difference views. Seat/phase filters select evidence;
they do not remove all observational confounding. Claims are gated by holdout replication,
cross-model and cross-budget stability, FDR, practical size, and
observed/causal agreement.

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
- The current public catalog restricts exposed model choices. Historical
  diagnostic keys in archived commands are not current CLI choices;
  `--include-diagnostics` is retained as a compatibility option.

## Adding a Game

1. Implement mutable state with exact apply/undo.
2. Implement the generic game contract.
3. Add observation and action encoding.
4. Add heuristic and fast search hooks only when valid.
5. Add no-hidden-information handling if the game has secrets.
6. Register the game in the registry/factories.
7. Add undo, legal-action, observation, and benchmark smoke tests.

International Checkers follows this contract with complete multi-capture
actions. Its rules action set enforces mandatory maximum capture; this is a
rule of the game, not search pruning. A one-state legal-action cache is keyed
by the state's mutation version and restored by undo, so search remains exact.
Its AlphaBeta leaf uses a capture-only quiescence extension. Low-budget MCTS
uses ordered progressive widening for flying-king positions, and the heuristic
agent performs an exact three-ply tactical response before static evaluation.

## Adding an Agent

1. Subclass `Agent`.
2. Implement `select_action(game, state)`.
3. Keep hidden-information safety outside the agent by relying on the wrapper.
4. Register the key in `agents/defaults.py` and any UI/benchmark registry only
   after the behavior is validated.

## Current Design Constraints

Profiling and scoring share effective-agent/provenance helpers in
`experiments/search_benchmarking.py`. Profiling derives stable per-case and
per-seat seeds; scoring preserves its historical seed schedule. Metadata
distinguishes outer determinization from internal beliefs and soft per-search
budgets. Local Solitaire checkpoints in `experiments/solitaire_diagnostics.py`
are private diagnostic fixtures, separate from public replay/export payloads.

Kingdomino's existing optional heuristic hook estimates SELECT utility by
placing a visible tile on scratch board state. It does not alter placement
rules or add recursive search. See the [performance follow-up](docs/reports/performance-followup-2026-09-30.md)
for validation and the estimator's horizon limits.

- No agent should rely on per-game private state unless the game exposes it as
  public information.
- Search hooks must stay generic and optional.
- Benchmarks should be paired and reproducible.
- General scoring must keep strength and latency separate rather than hiding
  them behind one opaque score.
- General scoring should add game-specific cases through `ScoringCase`
  factories, not by branching in the match runner.
- RL promotion must use pure `rl`, not guarded hybrids.


## Enforced correctness boundaries

Odin's ordinary `evaluate` remains the configurable greedy-agent evaluator.
`evaluate_search` uses consistent recorded-penalty and remaining-card scales,
with neutral partial deals, through `heuristic_fast` and `search_leaf_rewards`.
Rollouts include full legal responses on multi-card tables and rank them with
the existing public-information priors. These local hooks passed the
[two-player experiment and regression checks](docs/reports/odin-solution-experiments-2026-10-01.md);
strength at other budgets/player counts remains to be measured.

The two learners share schema validation in [rl/provenance.py](rl/provenance.py)
and position grouping in [rl/dataset_split.py](rl/dataset_split.py). Matching
tensor dimensions alone cannot establish compatibility.

The [Atlas guide](STRATEGY.md#campaign-compatibility-and-confirmation) describes
how the runner freezes a campaign, merges independent shards and checks claims.
Filtered views remain exploratory.

Bundled defaults live under `engine/config_defaults/`. The configuration
registry resolves local overrides separately so experiments can write
results without modifying installed resources.
