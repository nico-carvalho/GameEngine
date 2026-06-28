# Changelog

Compact record of current notable changes. Historical investigation detail
lives under `docs/archive/`.

## Unreleased

### Added

- Typed engine errors in `engine/errors.py`, used by environment, registries,
  and CLIs.
- Framework logging shim in `engine/logging.py`.
- Search observability through `Agent.last_search_stats()` and `SearchStats`.
- Strict/reproducible environment execution options.
- Direct chance sampling hook: `Game.sample_chance_action(state, rng)`.
- Fair benchmark runner and paired model-vs-model benchmark matrix.
- Search benchmark profiles and canonical model keys.
- Heuristic tuning flags for seat swaps, validation games, strict matches, and
  parallel workers.
- Explicit search profile keys including `mcts_trunc_8_fast`,
  `mcts_trunc_16_strong`, `mcts_trunc_30_long`, `is_puct_fast`, and
  `is_puct_strong`.
- `heuristic_tuned` agent/profile for config-backed heuristic weights.
- Fixed 4IR opening suites and prepared-state benchmark support.
- 4IR search-data generation from fixed openings and random non-terminal
  prefixes.
- Search-data root values, per-action values, tactical/hard-negative tags, and
  sample weights.
- `cli.prepare_rl_dataset --dedupe`, `--hash-split`, `--policy-temperature`,
  and `--tactical-targets`.
- 4IR supervised search training in `cli.train_search_policy`.
- 4IR auxiliary hard-label policy loss via `--hard-policy-loss-weight`.
- 4IR tactical data generation and modular RL utilities.
- Pure RL checkpoint scoring in `cli.score_rl_checkpoint`.
- Direct `.pt` checkpoint loading for pure RL.
- `--teacher-rollout-truncation-depth` for MCTS/IS-PUCT teacher data.
- Shared canonical search metadata helper used by MCTS, AlphaBeta/Minimax,
  BeliefAlphaBeta, IS-PUCT, heuristic agents, and RL tactical guard stats.
- Diagnostic PIMC model keys, `alphabeta_pimc_diagnostic` and
  `mcts_pimc_diagnostic`, for imperfect-information benchmark comparisons.
- General `cli.score_agents` scorecards with reward, average rank,
  top-reward rate, clean-game rate, average latency, and p95 latency for
  registered agents.
- Modular scoring framework split into typed scorecards, suite/case generation,
  registered-agent adapters, aggregation helpers, and a generic runner.
- `cli.score_agents --num-players` for multi-player games, with candidate
  rotation through every seat.
- Heuristic config promotion through `best_model.json`; default heuristic agents
  use promoted best weights when present, while `heuristic_tuned` still falls
  back through `latest.json`.
- Scorecard integrity metadata for fair wrapping, strictness, diagnostics, and
  promotion eligibility.
- RL dataset provenance sidecars with dataset hashes.
- Shared RL provenance helpers for sidecar paths, SHA-256, schema checks,
  promotion-safe validation, and sidecar writing.
- Shared benchmark/search-matrix match metrics helpers for W/D/L/reward/latency
  aggregation.
- Klondike Solitaire game module, UI renderer, action encoding, seeded deals,
  determinization, heuristic/search hooks, and regression tests.
- Shared `engine.action_policy` boundary with full-legal `rules`/`filtered`
  modes, `guarded` tactical shortcuts, and explicit `pruned` search subsets.

### Changed

- `rl` is the only RL key used for pure promotion scoring.
- Guarded RL was renamed to `rl_tactical_guarded`; `rl_forced` remains only as
  a deprecated compatibility alias.
- Guarded RL is not exposed as a normal UI model.
- Search-data training now uses prepared labels by default; tactical target
  shaping should be baked into JSONL during dataset preparation.
- Tactical oversampling is weight-based rather than duplicate-row based.
- Validation uses hash-based splits to avoid deterministic 4IR leakage.
- Scoring uses hard promotion gates instead of a composite score.
- RL checkpoint scoring now reuses the general scorecard and reports play score
  separately from hard-gate promotion status.
- Opening-suite scoring now treats `games_per_opponent` as repeats per fixed
  case instead of ignoring the requested sample count.
- Default heuristic agent construction uses promoted `best_model.json` weights
  when they exist.
- MCTS, IS-PUCT, environment, and game sessions resolve chance nodes through
  direct sampling hooks where available.
- MCTS tree reuse refuses imperfect-information reuse unless explicitly opted
  in.
- MCTS and IS-PUCT report richer rollout/search statistics.
- MCTS validates explicit zero/negative budgets and, for a positive time budget
  that expires before expansion, returns a legal deterministic fallback labeled
  with `zero_simulation_fallback=true`.
- Heuristic and MCTS root logic honor public forced actions where games expose
  them.
- Heuristic agents expose `last_search_stats()` with canonical shortcut labels.
- AlphaBeta/Minimax, BeliefAlphaBeta, and IS-PUCT populate canonical metadata
  keys while preserving existing algorithm-specific fields.
- Schotten Totten code-default heuristic weights were promoted after
  validation; config-backed tuned heuristics remain opt-in.
- Legacy benchmark, tournament, and parallel runs now use strict seeded fair
  match execution by default.
- Direct `Benchmark` and `Tournament` APIs prefer factories internally while
  preserving instance-based compatibility and recording reused-agent integrity.
- Tiny profiles and diagnostic model keys are marked non-promotion-eligible.
- Learning-ladder metrics are strict and marked as non-promotion evidence.
- Solitaire UI AlphaBeta/MCTS use rules-mode search actions; explicit `pruned`
  profiles remain opt-in search experiments.
- Solitaire AlphaBeta's recommended interactive depth is 2.
- Solitaire GA heuristic candidates use the same `guarded` action-policy mode
  as the UI heuristic.
- Solitaire loop avoidance is handled through scoring, action scoring, explicit
  search profiles, and terminal repeat guards, not a hidden non-human action
  filter.
- Single-player scoring and search benchmark cells run the candidate/model
  directly; reward `0` and turn-cap exhaustion are recorded as losses instead
  of draws.
- Solitaire determinizations preserve public repeat-position history while
  resampling hidden stock/tableau cards.
- Solitaire legal-action generation reuses tableau sequence and target checks,
  reducing raw `alphabeta_rules` cost without changing the legal move set.

### Fixed

- Repeated deterministic 4IR seeds no longer inflate confidence when
  `--opening-suite` and `--hash-split` are used.
- 4IR validation labels now match scoring labels when `--tactical-targets` is
  used.
- Schotten Totten exact claim proof avoids broad completion enumeration and
  preserves legal `CLAIM` semantics.
- Hidden-information search paths use determinization wrappers rather than
  reading private state.
- First heuristic promotion uses real scoring and avoids self-comparison through
  `heuristic_tuned` when no incumbent exists.
- RL promotion scoring rejects missing, unsafe, stale, or hash-mismatched
  validation provenance.
- Malformed provenance sidecars are reported as invalid JSON, not as missing
  provenance.
- BeliefAlphaBeta preserves single-legal-action metadata in search stats.
- MCTS forced-action metadata correctly reports when the forced action is also
  the only legal action.
- Non-belief search-data teacher bypasses are marked diagnostic and do not use
  sampled-world action-score labels.
- Solitaire browser actions are decoded by the adapter and validated by the
  live session/game instance, avoiding duplicate game construction in the UI
  adapter.
- Solitaire foundation clicks no longer emit a move to the wrong suit pile
  after selecting a waste/tableau card.

### Removed

- Guarded RL from the normal UI model list.
- `rl_forced` from benchmark CLI choices; compatibility remains in code only.
- Long operational notes from active docs; see historical reference docs.

## 0.1.0

- Initial generic game AI framework with core game interface, CLI play,
  baseline agents, and first game implementations.
