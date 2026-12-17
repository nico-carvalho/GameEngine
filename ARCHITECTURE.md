# Architecture

The game implementations own the rules. Match runners, browser sessions and
search algorithms call the same game API. The [documentation index](docs/README.md)
links to the individual workflows.

## System Layers

| Layer | Path | Responsibility |
|---|---|---|
| Engine | `engine/` | Generic game contract, environment, typed errors and seed derivation. |
| Games | `games/` | Rules, state mutation, observations, heuristics, search hooks. |
| Agents | `agents/` | `select_action(game, state)` implementations and wrappers. |
| Algorithms | `algorithms/` | AlphaBeta/Minimax, MCTS, evolutionary optimization, shared search results. |
| Experiments | `experiments/` | Match runner, scoring, parallel tournaments, heuristic tuning, paired benchmarks and profiling. |
| RL | `rl/` | Dataset preparation, Four-in-a-Row CNN and Schotten Totten MLP training, checkpoint evaluation. |
| CLI | `cli/` | User-facing commands around the engine. |
| Interface | `interface/` | Browser UI, WebSocket game sessions, renderer adapters. |
| Strategy | `strategy/` | Decision evidence, paired interventions, bias audits, claims, and Strategy Atlas data. |

The [factory](agents/factory.py) constructs agents. [Public imports](agents/defaults.py)
preserve the existing `agents.defaults` API. Model lifecycle,
compatibility, and experimental/diagnostic status are defined once in
`agents.model_catalog` and projected into scoring and interface manifests.
Every stochastic factory accepts a per-match seed.

[AgentRequest](agents/factory.py) carries a model key, context, [profile](agents/profiles.py),
label and explicit overrides. A missing time limit inherits the selected budget.
An explicit `None` clears it. Rollout depth `-1` uses the game recommendation
and `0` disables the cutoff. [Weight lookup](agents/weights.py) uses the exact
variant key and shares evaluation code within a game family.

[GameSpec.instantiate](games/registry.py) saves the registry key on the game,
including games built by callable factories. For a direct constructor the
registry checks the concrete class and variant before looking up base classes.
Ambiguous classes require `make_game(key)`. Standalone games can use generic
search. Registered games need an explicit [learning capability](rl/registry.py)
for data collection.

The tournament CLI sends the same recipes to [match_agents](experiments/parallel.py)
in sequential and parallel modes.
Each match resolves seats against its own game and seed. The match runner and
browser session prepare private observations once. The historical imports in
`engine.parallel` remain available. [Heuristic tuning](experiments/heuristic_tuning.py)
owns fitness, validation and promotion. The CLI parses options and starts the run.

## Playing profiles

The browser sets the reference for normal play. The names `interactive` and
`tournament` are retained in reports. Both select the same [settings](agents/profiles.py)
and [constructor](agents/factory.py). The [catalog](agents/model_catalog.py)
supplies the eight computer opponents plus the separate human seat.

| Key | Default decision | What to preserve |
|---|---|---|
| `random` | Uniform legal choice | Per-seat random stream |
| `heuristic` | Game evaluator | Variant weights and the Solitaire lookahead cache |
| `alphabeta` | Game depth, transposition table | Both Klondike variants use iterative deepening at depth 2 with 25 ms per inner search |
| `belief_alphabeta` | Game depth, eight internal worlds | Risk penalty of 0.25 times the standard deviation |
| `mcts` | 500 iterations, game rollout depth | Reuse where safe. Klondike uses all legal moves and disables the game rollout policy |
| `mcts_trunc_8_fast` | Truncation 8, adaptive stopping, 25 ms | The deadline takes precedence over the nominal 500 iterations |
| `is_puct` | Up to 100 iterations | Actor information sets and internal sampling |
| `is_puct_fast` | Up to 50 iterations, truncation 8 | Adaptive stopping and a 25 ms deadline |

For imperfect information, ordinary agents receive 20 sampled worlds per
move, four in either Solitaire variant. The [wrapper](agents/determinization.py)
skips agents handling their own beliefs and humans. Perfect-information
games need no wrapper. Use `--pimc-worlds` to override only outer sampling.
A request's explicit settings take precedence over a custom profile, followed
by game defaults. Each agent built from a request keeps its `play_profile`.
The match runner reads it after seat rotation, including for prebuilt agents
and agents returned by a custom factory. A match-wide override applies to
all competitors that need outer sampling. `MatchResult.pimc_worlds` records
the configured budgets in seat order, including for seats that bypass sampling.
The report uses a single count for equal budgets or a count per competitor.
If a custom factory varies a competitor's budget across deals, that entry
lists all distinct configured counts in ascending order.
A timed search may choose a different legal action on a busier machine.

The [arena](experiments/arena.py) builds fresh seats for each seeded deal.
In a multiplayer game it rotates the candidate and compares rewards. In
solo play it compares two copies of the same initial state. The tournament
plays each ordered arrangement, sharing the deal sequence across solo entrants.
In either mode, internal turn caps cannot earn a win. In a paired solo
series a cap on either side invalidates the comparison. Strict tournaments
propagate the engine exception and its partial result to the caller, including
when a match runs in a worker process. The course arena
requires a full series of eligible rounds for promotion.
Reaching the arena's external turn cap also consumes an attempt. A cancelled
human session stops the CLI before it records a result or updates Elo.

The [parity tests](tests/contracts/test_play_profiles.py) compare effective
settings with a live browser session. Keep named [benchmark budgets](docs/BENCHMARKS.md),
the genetic tuner and training teachers explicit. `legacy_batch` retains the
earlier 300-iteration setting and one outer world for historical comparisons.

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

Every game supplies the properties `name` and `num_players` and implements these eight methods.

```python
initial_state()
current_player(state)
legal_actions(state)
apply_action(state, action)
undo_action(state, undo_token)
is_terminal(state)
rewards(state)
clone_state(state)
```

Games with private information must mask observations and information keys.
Games with explicit chance turns supply outcomes and probabilities. Learners
using discrete actions require consistent codecs and masks. The registry
declares explicit chance turns, browser renderer, Atlas and supervised learning
independently. A shuffled deal can occur without a chance turn.
[GameSpec](games/registry.py) validates player counts and supported options.
`spec_for_game` resolves direct instances by class and rules variant. Both
Klondike variants share the `solitaire` family and have separate configuration keys.

Search hooks are optional. The default heuristic returns zero. The following
hooks support search and learning.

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
heuristic(state, player_id)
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

### Klondike variants

[SolitaireGame](games/solitaire/game.py) keeps mutation, undo snapshots,
repetition counts and invalidation together. [State](games/solitaire/state.py)
owns position caches. [Generation and direct validation](games/solitaire/rules.py)
use the same [placement predicates](games/solitaire/placement.py) for both variants.
The engine builds masks using the [action codec](games/solitaire/encoding.py).
[Observations](games/solitaire/observations.py) expose the actor view.
[Information sets](games/solitaire/information.py) handle redaction and resampling.

[Tactics](games/solitaire/tactics.py) score candidates with shared context.
[Rollouts](games/solitaire/rollout.py) can select a priority subset without
enumerating all moves. The full legal path remains independent of this ranking.

## Action Policy Boundary

Agents and search code should not call game-specific policy hooks directly.
Use `engine.action_policy.select_actions`, which separates four meanings:

- `rules`: exactly `game.legal_actions(state)`.
- `filtered`: full legal actions modulo exact future-equivalence classes.
- `guarded`: the same exact equivalence reduction plus optional `forced_action`.
- `pruned`: validate the subset from `game.search_actions`, fall back to all
  legal actions for an empty subset, then reduce exact equivalents.

This keeps rules and tactical shortcuts distinct.
Exact equivalence is not heuristic pruning: one representative is retained only
when the game supplies an equal-future key. Human/rules mode remains untouched.
`forced_action` is a root shortcut/guard, not a legal-action rule. It is useful
for tactical agents and diagnostics, but pure training and promotion should use
unforced search policies unless the guarded behavior is explicitly part of the
experiment label.

Both Klondike variants use `rules` for ordinary AlphaBeta and standard MCTS.
The heuristic, its GA tuning candidates and fast MCTS use `guarded`. These
variants supply no forced action or equivalence reduction, so both modes
retain all legal actions. The recommended AlphaBeta depth is 2. Explicit
experiments can use `pruned` to study a smaller set of search actions.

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

[Minimax](algorithms/minimax/search.py) keeps recursive search next to each
apply and undo pair. [Transpositions](algorithms/minimax/transposition.py)
handle keys, action orientation and bounds. [Chance sampling](algorithms/minimax/chance.py)
selects outcomes. [Control](algorithms/minimax/control.py) tracks work and
deadlines for one search. The [agent](agents/tree_search_agent.py) selects
the budget. Games supply ordering, extensions, evaluation and symmetry hooks.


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

Schotten Totten, Odin, both Solitaire variants and Kingdomino have hidden
information. Use [`wrap_if_imperfect`](agents/determinization.py) at the point
where each seat is prepared. It calls `sample_determinization` for ordinary
agents so the inner search receives a world consistent with the actor's view.
Belief AlphaBeta and both IS-PUCT models declare
`handles_imperfect_information` and manage their own samples. Human players
receive the actor view. See the [privacy tests](tests/contracts/test_no_cheating.py).

## RL Architecture

4IR is the primary policy/value learning workflow. Schotten Totten also has a
game-specific MLP learner. Generic self-play for games without a parameter
learner is explicitly a collection/demo workflow.

[LearningSpec](rl/contracts.py) describes capabilities in the [runtime
registry](rl/registry.py). Collection uses the actual game instance to record
rules, dimensions and variant. The CLI calls the selected adapter. Model
operations load Torch on demand. The [course registry](rl/learn/common/registry.py)
is independent. The `policy_only` selector reads an observation and legal mask.
Four in a Row also supplies `policy_value_lookahead` for state-based play.
See [adding a learner](RL.md#runtime-capabilities).

Four-in-a-Row supervised data flow

```text
teacher search result
  -> SearchDataExample JSONL
  -> prepare_rl_dataset (+ rl.provenance sidecar)
  -> TrainingExample tensors
  -> rl.games.four_in_a_row.imitation
  -> checkpoint best.pt/latest.pt
  -> score_rl_checkpoint hard gates + provenance check
```

RL components remain available to training/checkpoint workflows, but RL and
diagnostic hybrids are not part of the generic public model registry.

RL provenance helpers live in `rl.provenance`. They own sidecar paths, dataset
SHA-256 calculation, schema checks, promotion-safe validation, and sidecar
writing for prepared and transformed datasets.

## Benchmark Architecture

Use `experiments.match_runner.run_match` for batch matches. It centralizes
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
- Single-player scorecards use the agent's reward directly. Positive reward
  counts as a win and zero as a loss. A turn cap counts as a descriptive loss
  and makes the game ineligible for promotion. The report records the cutoff
  separately from a completed loss.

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
3. Use the wrapper for hidden information. Only declare
   `handles_imperfect_information` when the agent enforces the actor's
   information boundary itself.
4. Register metadata in `agents/model_catalog.py`, implement the recipe and
   allowed overrides in `agents/factory.py`, then verify the web manifest,
   profiler matrix, arena and both tournament modes.

## Current Design Constraints

Profiling and scoring share effective-agent/provenance helpers in
`experiments/search_benchmarking.py`. Profiling derives stable per-case and
per-seat seeds. [Scoring](experiments/scoring_runner.py) uses the v2 seed
schedule. Seat rotations share the deal and chance stream, with separate
streams for agents and sampled worlds. Metadata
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

[CampaignPlan](strategy/planning.py) supplies seat lineups, seed blocks, forced
openings and match identifiers. [Queries](strategy/queries.py) decode SQLite
rows and validate collection against the frozen schedule. [Analysis](strategy/analysis.py)
combines [outcomes](strategy/outcomes.py), [maps](strategy/maps.py) and
[claims](strategy/claims.py). Game adapters own treatment labels and symmetry.
[Provenance](strategy/provenance.py), [publication](strategy/publication.py)
and [recovery](strategy/recovery.py) protect the original database and exports.
Source changes require a new campaign ID. Resume an unfinished run with its
original sources. Completed schema 6 campaigns remain readable.

The [Atlas controller](interface/static/analysis.js) owns the current selection
and ignores stale responses. The template loads [requests](interface/static/atlas_api.js),
[charts](interface/static/atlas_charts.js) and [exports](interface/static/atlas_exports.js)
before the controller.

Bundled defaults live under `engine/config_defaults/`. The configuration
registry resolves local overrides separately so experiments can write
results without modifying installed resources.
