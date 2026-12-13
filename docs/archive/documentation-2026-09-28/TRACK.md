> Historical snapshot preserved on 28 September 2026. Dates, metrics, commands and worktree status below describe earlier work, not current instructions. Start with the [documentation index](../../README.md).

# Solitaire Heuristic Optimization Track

Purpose: durable handoff for continuing Solitaire heuristic optimization after
context restarts. Re-read this file before making further changes.

## Current Worktree State

The current optimization work is uncommitted. It includes:

- Generic `Game.action_heuristic_context` and
  `Game.action_heuristic_from_context` hooks.
- `HeuristicAgent` uses those hooks to score a candidate while the child state
  is still applied, avoiding Solitaire's previous second apply/undo cycle in
  action-local scoring.
- Generic `Game.heuristic_agent_value` hook lets games own the child-state
  value calculation used by `HeuristicAgent`. Solitaire overrides it to reuse
  the already-applied child state and skip a duplicate terminal/evaluator path
  on known non-terminal children while preserving terminal-child reward
  semantics.
- Generic `Game.heuristic_action_score` hook lets a game fully score a
  heuristic candidate action before the generic apply/evaluate/undo loop.
  Solitaire overrides it for default and tagged weighted evaluators so
  candidate scoring uses `_apply_action_without_recording`, computes exact and
  public repeat counts once, applies the same repeat penalties/terminal-loss
  semantics, and avoids temporary `record_current_position()` mutations.
- Solitaire default heuristic weights were changed from:
  - `foundation=0.52`
  - `face_up_tableau=0.20`
  - `hidden_tableau=0.17`
  - `mobility=0.00`
  - `empty_columns=0.04`
  - `waste_access=0.04`
  - `ordered_tableau=0.03`
  to:
  - `foundation=0.52`
  - `face_up_tableau=0.30`
  - `hidden_tableau=0.19`
  - `mobility=0.00`
  - `empty_columns=0.02`
  - `waste_access=0.04`
  - `ordered_tableau=0.00`
- Solitaire cards now cache the immutable full deck and store `id`/`color` as
  frozen fields, reducing hot key-generation property overhead.
- Solitaire evaluation now skips zero-weight optional features. This matters
  for `ordered_tableau=0.00`, which avoids scanning tableau ordering during
  every heuristic evaluation.
- Solitaire evaluation has a `evaluate_non_terminal` helper used by the
  `heuristic_agent_value` override. Weighted heuristic evaluators created by
  `agents.defaults.make_weighted_heuristic` are tagged with their game key and
  weight dict so GA candidates can also use this fast path.
- Candidate scoring now asks `evaluate_non_terminal(..., apply_repeat_penalty=False)`
  and subtracts the simulated post-record repeat penalty directly. This avoids
  computing the current repeat penalty just to cancel it back out, and better
  matches the old applied-state scoring path when values saturate near the
  heuristic bounds.
- Solitaire evaluation computes face-up and face-down tableau counts in one
  local pass instead of using two separate state-property scans.
- `SolitaireState.position_keys()` computes exact and public position keys
  together for paired repeat-history lookups, while `position_key()` and
  `public_position_key()` remain single-purpose for callers that only need one
  key.
- Solitaire candidate scoring computes the child `is_won` flag once and passes
  it through repeat-count/value helpers, avoiding a duplicate foundation scan
  per temporary child action.
- Solitaire action-score metadata reuses the already-computed
  `reveals_hidden` flag when deriving `direct`, avoiding a duplicate
  `_tableau_move_reveals_hidden` call during root action-context construction.
- Solitaire action-score metadata is now stored as a fixed
  `(direct, reveals_hidden, creates_empty)` tuple instead of a tiny dict,
  reducing per-candidate dict creation and string-key lookups while preserving
  the same scoring fields.
- Removed the stale `no_progress_available` field/parameter from Solitaire's
  action-scoring context and `_score_action_heuristic`; the scorer no longer
  used it.
- GA tuning has outcome-aware Solitaire scoring, seed-batch rotation, compact
  abort reporting, and suppressed expected max-turn warning spam. GA `aborts`
  count only non-clean matches from `MatchResult.abort_reason`; clean Solitaire
  terminals such as `loss:repeated_position` remain losses. The validation
  abort-rate gate is `validation_report.aborts / validation_report.games`.

## Hard Constraints

- Do not prune legal moves for the heuristic. The heuristic must see the full
  legal action set and choose the best move from it.
- Do not keep a scoring change unless it improves measured play quality or
  speed with evidence.
- Seeds `2` and `8` are known finishable probe seeds and should stay in the
  quick benchmark.
- Use broader seed suites because Solitaire is luck-heavy. Current comparison
  suites used `0..49`, `50..99`, `100..149`, and combined `0..149`.

## Accepted Evidence So Far

Baseline before the heuristic fast hook and new weights:

- Probe seeds `2/8`: `112/134` turns.
- Seeds `0..49`: `22/50` wins, `26` repeated-position losses, `2` max-turn
  aborts, avg winning turns `136.2`, avg all turns `143.4`.
- Seeds `0..149`: `57/150` wins, `76` repeated-position losses, `17` aborts,
  avg winning turns `139.1`, avg all turns `157.4`.
- 10-game profiler batch around seeds `80000..80009`: about `5.15s` before
  card-field optimization; about `4.37s` after card fields/full-deck cache.

Current accepted behavior after setting `ordered_tableau=0.00` and skipping
zero-weight ordered scans:

- Probe seeds `2/8`: `103/118` turns.
- Seeds `0..49`: `23/50` wins, `24` repeated-position losses, `3` max-turn
  aborts, avg winning turns `119.0`, avg all turns `137.0`.
- Seeds `50..99`: `16/50` wins, `26` repeated-position losses, `8` aborts,
  avg winning turns `123.3`, avg all turns `166.4`.
- Seeds `100..149`: `25/50` wins, `20` repeated-position losses, `5` aborts,
  avg winning turns `124.2`, avg all turns `151.2`.
- Seeds `0..149`: `64/150` wins, `70` repeated-position losses, `16` aborts,
  avg winning turns `122.1`, avg all turns `151.6`.
- Current 10-game batch around `80000..80009`: same outcome shape as before
  (`3` wins, `5` repeated-position losses, `2` max-turn aborts). Latest
  repeated unprofiled hot-batch runs after `heuristic_action_score` were
  `1.20s`, `1.16s`, `1.17s`, `1.12s`, and `1.11s`. The prior checkpoint before
  the no-recording scorer was `2.16s`.
- Profile after `heuristic_action_score`: about `5.35M` calls on
  `80000..80009`. `record_current_position()` is no longer in candidate
  scoring; remaining hot spots are `heuristic_action_score`,
  `_candidate_repeat_counts`, `_immediate_progress_signatures`,
  `position_key`, `public_position_key`, and `evaluate_non_terminal`.
- Profile after repeat-penalty simplification and one-pass tableau visibility
  counts: about `4.87M` calls / `3.14s` profiler time on `80000..80009`.
  `evaluate_non_terminal` cumulative time dropped to about `0.19s`.
- Profile after paired `position_keys()` lookup: about `4.80M` calls on
  `80000..80009`. Profiler wall time was noisy (`3.67s`), but repeated
  unprofiled hot-batch runs stayed in the accepted range: `1.18s`, `1.31s`,
  `1.36s`, `1.06s`, and `1.29s`.
- Profile after reusing the child `is_won` value in candidate scoring:
  about `4.73M` calls / `2.85s` profiler time on `80000..80009`.
- Profile after reusing `reveals_hidden` in `_action_score_info`: about
  `4.70M` calls on `80000..80009`. Wall time was noisy in that run
  (`3.93s` profiler time), but the call count moved in the expected direction.
- Profile after removing stale `no_progress_available`: about `4.69M` calls /
  `2.77s` profiler time on `80000..80009`.
- Post-`heuristic_agent_value` benchmark:
  - seeds `0..49`: `23/50` wins, `24` repeated-position losses, `3` aborts,
    avg winning turns `119.0`, avg all turns `137.0`, wall time `8.27s`
  - seeds `50..99`: `16/50` wins, `26` repeated-position losses, `8` aborts,
    avg winning turns `123.3`, avg all turns `166.4`, wall time `9.20s`
  - seeds `100..149`: `25/50` wins, `20` repeated-position losses, `5` aborts,
    avg winning turns `124.2`, avg all turns `151.2`, wall time `9.92s`
  - weighted rules path on seeds `0..49`: same `23/50` outcome and `103/118`
    probe turns, wall time `8.51s`
- Post-`heuristic_action_score` benchmark:
  - prototype compared action scores and best actions against the previous
    applied-state scorer on seeds `0..19`, `80000`, `80004`, and `80005`.
  - seeds `0..49`: `23/50` wins, `24` repeated-position losses, `3` aborts,
    avg winning turns `119.0`, avg all turns `137.0`; repeated wall-time checks
    were `5.78s` and `6.14s` after an initial noisy `13.40s` run.
  - seeds `50..99`: `16/50` wins, `26` repeated-position losses, `8` aborts,
    avg winning turns `123.3`, avg all turns `166.4`.
  - seeds `100..149`: `25/50` wins, `20` repeated-position losses, `5` aborts,
    avg winning turns `124.2`, avg all turns `151.2`.
  - weighted rules path on seeds `0..49`: same `23/50` outcome and `103/118`
    probe turns.
- Post-repeat-cleanup / one-pass-count benchmark:
  - seeds `0..49`: `23/50` wins, `24` repeated-position losses, `3` aborts,
    avg winning turns `119.0`, avg all turns `137.0`, wall time `5.93s`
  - seeds `50..99`: `16/50` wins, `26` repeated-position losses, `8` aborts,
    avg winning turns `123.3`, avg all turns `166.4`, wall time `7.19s`
  - seeds `100..149`: `25/50` wins, `20` repeated-position losses, `5` aborts,
    avg winning turns `124.2`, avg all turns `151.2`, wall time `7.65s`
  - weighted rules path on seeds `0..49`: same `23/50` outcome and `103/118`
    probe turns, wall time `6.56s`
- Post-paired-key benchmark:
  - seeds `0..49`: `23/50` wins, `24` repeated-position losses, `3` aborts,
    avg winning turns `119.0`, avg all turns `137.0`, wall time `6.43s`
  - seeds `50..99`: `16/50` wins, `26` repeated-position losses, `8` aborts,
    avg winning turns `123.3`, avg all turns `166.4`, wall time `6.09s`
  - seeds `100..149`: `25/50` wins, `20` repeated-position losses, `5` aborts,
    avg winning turns `124.2`, avg all turns `151.2`, wall time `6.75s`
  - weighted rules path on seeds `0..49`: same `23/50` outcome and `103/118`
    probe turns, wall time `5.54s`
- Post-`is_won` reuse benchmark:
  - seeds `0..49`: `23/50` wins, `24` repeated-position losses, `3` aborts,
    avg winning turns `119.0`, avg all turns `137.0`, wall time `4.57s`
  - seeds `50..99`: `16/50` wins, `26` repeated-position losses, `8` aborts,
    avg winning turns `123.3`, avg all turns `166.4`, wall time `5.45s`
  - seeds `100..149`: `25/50` wins, `20` repeated-position losses, `5` aborts,
    avg winning turns `124.2`, avg all turns `151.2`, wall time `7.54s`
  - weighted rules path on seeds `0..49`: same `23/50` outcome and `103/118`
    probe turns, wall time `7.79s`
- Post-action-info cleanup benchmark:
  - seeds `0..49`: `23/50` wins, `24` repeated-position losses, `3` aborts,
    avg winning turns `119.0`, avg all turns `137.0`
  - seeds `50..99`: `16/50` wins, `26` repeated-position losses, `8` aborts,
    avg winning turns `123.3`, avg all turns `166.4`
  - seeds `100..149`: `25/50` wins, `20` repeated-position losses, `5` aborts,
    avg winning turns `124.2`, avg all turns `151.2`
  - weighted rules path on seeds `0..49`: same `23/50` outcome and `103/118`
    probe turns
  - wall times were noisy/slower across all blocks in this run, so do not use
    them as a claimed speed gain; keep the change only as a small duplicated
    computation cleanup with behavior-equivalent results.
- Post-`no_progress_available` removal benchmark:
  - seeds `0..49`: `23/50` wins, `24` repeated-position losses, `3` aborts,
    avg winning turns `119.0`, avg all turns `137.0`, wall time `6.24s`
  - seeds `50..99`: `16/50` wins, `26` repeated-position losses, `8` aborts,
    avg winning turns `123.3`, avg all turns `166.4`, wall time `7.39s`
  - seeds `100..149`: `25/50` wins, `20` repeated-position losses, `5` aborts,
    avg winning turns `124.2`, avg all turns `151.2`, wall time `9.07s`
  - weighted rules path on seeds `0..49`: same `23/50` outcome and `103/118`
    probe turns, wall time `6.93s`
- Post-action-info tuple benchmark:
  - probe seeds `2/8`: `103/118` turns.
  - seeds `0..49`: `23/50` wins, `24` repeated-position losses, `3` aborts,
    avg winning turns `119.0`, avg all turns `137.0`, wall time `7.15s`
  - seeds `50..99`: `16/50` wins, `26` repeated-position losses, `8` aborts,
    avg winning turns `123.3`, avg all turns `166.4`, wall time `7.97s`
  - seeds `100..149`: `25/50` wins, `20` repeated-position losses, `5` aborts,
    avg winning turns `124.2`, avg all turns `151.2`, wall time `8.95s`
  - hot batch `80000..80009`: same `3` wins, `5` repeated-position losses,
    `2` max-turn aborts. Direct A/B profile against dict metadata reduced
    total calls from about `4,668,687` to `4,635,180` and reduced
    `_score_action_heuristic` cumulative time from about `0.058s` to `0.035s`.
    Overall profiler wall time stayed noisy (`3.60s` dict vs `3.69s` tuple),
    so count/function-local time are the speed evidence for keeping this.
  - repeated unprofiled hot-batch runs with tuple metadata: `1.36s`, `1.25s`,
    `1.45s`, `1.36s`, `1.47s`.

## Bounded Public Lookahead (July 2026)

The default Solitaire heuristic now remains a full-root greedy evaluator but
uses a game-specific, tightly bounded public-state refinement when the greedy
choice is an unsafe foundation commitment or a true tableau-column cycle.
Implemented mechanisms:

- depth-2, branch-6 lookahead with a 96-node and 25ms hard budget;
- a 4096-entry generation-scoped LRU transposition table whose compact key
  excludes the large repetition dictionaries;
- path-local cycle rejection on the second occurrence;
- tableau-column symmetry reduction based on hidden count plus ordered visible
  cards, while retaining card suits and foundation-suit identities;
- conservative dominance for repeated stock flow, pointless complete-King
  column permutations, equivalent empty-column targets, and the existing
  inverse/unproductive move gates;
- propagation of sole legal non-stock moves and provably safe foundation moves;
- ordered descendants using the shared Solitaire action priority.

The root still scores every legal action. The refinement only overrides greedy
when its score advantage exceeds `0.30`; lower margins were rejected because
they increased turns or reduced holdout quality. The full POMDP proposal was
also rejected for the default policy: the engine already exposes observations,
hidden-state determinizations, and a particle-style PIMC wrapper, while exact
belief branching over hidden card permutations would miss the millisecond
latency target. A future POMCP experiment is reasonable only as an opt-in
research profile, not as the production Solitaire heuristic.

Final PIMC K=1 benchmark (`max_turns=400`):

- probes `0/2/8`: all wins in `132/103/118` turns;
- seeds `0..49`: `23/50` wins, avg winning turns `118.61` versus the
  remeasured greedy baseline `119.0`;
- seeds `50..99`: `16/50` wins, avg winning turns `123.5`;
- seeds `100..149`: `26/50` wins, avg winning turns `130.88`;
- holdout `50..149`: unchanged `42/100` wins and unchanged combined avg
  winning turns `128.07` versus the pre-lookahead baseline;
- combined `0..149`: `65/150` wins and avg winning turns `124.72`;
- block average decision latency `1.31..1.77ms`, p95 `4.34..6.03ms`, maximum
  `39.68ms`.

The three-probe cProfile run executed about `3.59M` calls in `2.65s`. The main
cumulative costs were root `heuristic_action_score` (`1.31s`), bounded
refinement (`0.84s`), `_immediate_progress_signatures` (`0.55s`), paired
position keys (`0.55s`), and descendant dominance/action selection (`0.26s`).
Canonical public keys were only `0.042s`, so future speed work should target
candidate scoring and descendant action generation rather than weakening the
symmetry key.

## Rejected Experiments

Aggressive action-local penalties were tested and rejected:

- Stronger penalty for neutral tableau splits reduced split moves and improved
  seed `8`, but reduced win count on seeds `0..49`.
- Stronger foundation-to-tableau penalty reduced backtracks but worsened seed
  `8` and reduced win count.
- A milder all-in action-scoring variant still reduced win count.

Conclusion: keep the fast action scoring path, but preserve conservative
action constants unless new evidence proves a better variant.

Known-legal apply hook was tested and rejected:

- Added a generic `apply_known_legal_action` hook and a Solitaire override to
  skip redundant legality validation inside `HeuristicAgent`.
- Behavior stayed identical on probe and `0..49`, but the measured 10-game
  profile worsened/noise-regressed from the current accepted `~3.63s` to about
  `4.10s`, and `0..49` wall time was also worse in that run.
- The hook and override were removed. Do not reintroduce this exact approach
  without stronger evidence.
- Post-removal quick check returned to accepted behavior:
  - seeds `2/8`: `103/118`
  - seeds `0..49`: `23/50` wins, avg winning turns `118.9`
  - focused tests passed
  - profiler timing was noisy in the immediate post-removal check, but function
    counts returned to the accepted fast-context shape; use broader wall-time
    batches before claiming another speed delta.

Empty-column removal was tested and rejected:

- `empty_columns=0.00` with `ordered_tableau=0.00` reduced quality on seeds
  `0..49`: `22/50` wins instead of `23/50`, one additional max-turn abort, and
  seed `2` slowed from `103` to `121` turns.
- `empty_columns=0.01` with `ordered_tableau=0.00` matched the `0..49` outcome
  count but did not beat the accepted `empty_columns=0.02` behavior, so the
  default empty-column weight stays at `0.02`.

Alternative `position_keys()` implementation was tested and rejected:

- Tried building each exact tableau column once and deriving the public column
  from it to avoid reading `TableauCard.card.id` twice.
- Focused behavior tests passed, but the profiler regressed: `position_keys()`
  cumulative time rose to about `1.11s` and hot-batch profiler time to about
  `4.64s`.
- Reverted to the separate tuple-comprehension version, which is faster in the
  measured hot path.

Progress-context guard was tested and rejected:

- Tried delaying `_immediate_progress_signatures(state)` in
  `action_heuristic_context` unless at least one root action was a non-direct
  setup move.
- Focused behavior tests passed, but on `80000..80009` it skipped too few
  progress-signature calls (`10086` to `10031`) and added per-root metadata
  traversal overhead. Hot-batch profiler time regressed to about `4.70s`.
- Reverted to the simpler eager progress-context computation.

Candidate repeat-count return cleanup was tested and rejected:

- Tried changing `_candidate_repeat_counts()` to return only
  `(exact_after, public_after, repeat_loss)` because the caller discarded the
  two pre-record counts.
- Focused candidate-scoring/GA tests passed, probe seeds `2/8` stayed
  `103/118`, and seeds `0..49` stayed `23/50` wins, `24` repeated-position
  losses, `3` max-turn aborts.
- Direct A/B on the fixed `80000..80009` hot batch did not show a speed win:
  simplified tuple profile was about `4,668,687` calls / `3.65s`, while the
  previous tuple shape was about `4,668,677` calls / `3.57s`.
- Left the previous tuple shape in place. Do not retry this exact cleanup
  without stronger evidence.

## Useful Benchmark Snippets

Quick probe should always include:

- seeds `2` and `8`
- seeds `0..49`
- at least one holdout block such as `50..99` or `100..149`

Use `ActionPolicyMode.RULES` for heuristic benchmarks when checking "full legal
awareness"; do not switch to `PRUNED`.

Commands that have passed recently:

```powershell
python -m pytest tests\ -q
npm.cmd test
```

Recent passing results:

- `pytest tests\ -q`: `620 passed, 11 skipped`
- `npm.cmd test`: `37 passed`

## Next Optimization Ideas

1. Profile `HeuristicAgent` candidate evaluation deeper. Current hotspots after
   accepted changes are still `apply_action`, `record_current_position`,
   `position_key`, `public_position_key`, `_immediate_progress_signatures`, and
   `evaluate`.
2. Consider a public game hook for evaluation-only temporary apply that avoids
   mutating repeat history, but be careful: repeated-position terminal behavior
   currently depends on recording. Any such hook must preserve action scoring
   and terminal-loss semantics.
3. Investigate reducing repeated key recomputation in candidate scoring by
   reusing the undo token's recorded key/count data if a clean generic hook can
   be designed.
4. Explore small evaluator features only if benchmarked:
   - penalize high public repeat count earlier,
   - small bonus for waste-to-tableau moves that enable a reveal/foundation move,
   - discourage mid-sequence tableau splits without blocking useful full-column
     moves.
5. Any new heuristic weights should be checked against old weights on
   `0..149`, not just the probe seeds.
