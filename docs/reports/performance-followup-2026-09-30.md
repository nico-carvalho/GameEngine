# Performance follow-up, 30 September 2026

This record separates engineering acceptance from experimental conclusions. The
original September baseline files and promoted configurations remain intact.
A pre-edit snapshot of 380 source/configuration/documentation files, content
hashes and the dirty tracked diff is preserved at
`.codex_tmp/performance-before-20260929/`. Measurements use the `game-engine`
Python 3.12.13 environment; experiments ran serially, without competing benchmark
processes. New artifacts are in `artifacts/performance-followup-20260929/`.
Generated local artifacts are ignored; this report and permanent tests are the
durable record. Completed integration checks are recorded below.

## 1. Profiling and provenance

The profiling CLI accepts `--pimc-worlds` and `--num-players`. Defaults remain one
outer world and the game's default player count. Stable SHA-256-derived deal,
chance, agent and per-seat determinization seeds depend on base seed/game/player
count/case, not the matrix's ordering. Every seat gets a fresh agent. Both full
and bounded paths receive the same seeded wrappers; belief/IS-PUCT agents are
not double wrapped. The profiled model occupies seat 1 (seat 0 for Solitaire);
these profiles are not balanced strength experiments.

Additive metadata records requested profile/settings, effective constructed
budgets, seats/seeds, outer versus internal beliefs, action policy/tree reuse,
resolved heuristic weights or code-default identity, Python/platform and runtime
source content hash including dirty/untracked Python files. Generated artifacts,
dependencies and environment files are excluded. Scorecards retain their legacy
seed schedule and record it explicitly; this change does not rewrite historical
scores. The profiling JSON remains a list with the original fields.

Cutoffs have no model/random reward and are labeled separately from normal
termination and failure. A real profile error causes a nonzero batch exit after
all available records are saved. Latencies from cProfile are labeled instrumented.

Initial acceptance: 54 profiler/scoring/fair-benchmark tests passed. Fresh-process
matrix reordering/insertion and bounded/full action-prefix tests cover seeded
agents, multiplayer and chance flow. An 18-record six-game smoke (Random,
AlphaBeta and fast MCTS, tiny profile, eight worlds, one model decision) completed
without errors. Timed MCTS is checked for legal execution and metadata, not
identical choices under instrumentation. Later integrated counts appear below.

## 2. Kingdomino SELECT

The existing `heuristic_action_score` hook now evaluates a visible draft tile's
best legal placement on the acting player's current board. It uses scratch
state, preserves king ownership/pending-tile timing, accepts custom evaluators,
and leaves non-SELECT scoring unchanged. No-current-fit uses a current discard
estimate. Legal-order ties remain stable. The estimate does not jointly place
pending tiles or price all future draft-order benefits. No game rules, action
codec or weight schema changed.

84 targeted Kingdomino/rules tests passed, including independent expected scores
for a four-cell crowned domain and a border-constrained eight-cell domain;
no-fit/full boards, rotations, 2/3/4 players, two kings/later drafts/final row,
custom evaluator/error cleanup, hidden-state invariance and relabeling.

The manifest froze 24 new two-player deal blocks and eight blocks each at three
and four players, with every candidate seat, eight outer worlds and a 1000-turn
cap. Controls execute the preserved dirty source in a separate process;
opponents are unchanged seeded Random. Variant order alternates by deal.
No post-hoc extension or opponent-policy substitution occurred.

| Players | Independent deals | Games per variant | Before reward | After reward | Paired difference (95% deal bootstrap) | Before/after mean ms | Before/after p95 ms |
|---|---:|---:|---:|---:|---|---|---|
| 2 | 24 | 48 | 0.2292 | 0.8958 | +0.6667 [0.5208, 0.7917] | 4.90 / 8.61 | 19.86 / 20.69 |
| 3 | 8 | 24 | 0.1250 | 0.9167 | +0.7917 [0.6250, 0.9583] | 5.22 / 8.20 | 19.49 / 21.65 |
| 4 | 8 | 32 | 0.0938 | 0.9375 | +0.8438 [0.6563, 0.9688] | 5.33 / 9.60 | 19.57 / 25.94 |

All 208 games were clean. Bootstrap averages seats within each deal, then
resamples paired deals (10,000 resamples, fixed seed); seats and decisions are
not independent samples. This bounded pilot supports improvement against Random,
with modest extra mean cost within the declared 100 ms mean/250 ms p95 usability
target. It does not establish superiority against search or promotion readiness.
Eight-deal multiplayer intervals are exploratory. No weights were promoted.

Artifacts: `kingdomino-manifest.json`, `kingdomino-results.jsonl`,
`kingdomino-summary.json`; local reproduction helper `.codex_tmp/kingdomino_trial.py`.

## 3. Solitaire budgets and diagnostics

Both scoring and profiling accept `--alphabeta-time-limit-sec`. Omission preserves
unlimited ordinary AlphaBeta. The value must be finite and positive. It reaches
ordinary AlphaBeta candidates and opponents through the shared profile/factory,
using existing iterative deepening, completed iterations, timeout metadata and
legal fallback. It does not cap Belief AlphaBeta or MCTS. The limit is cooperative
per inner search: eight worlds multiply work and long helpers can overrun it.

`python -m cli.diagnose_solitaire` is an opt-in one-deal local diagnostic. It writes
start/finish records, retains timeout/depth/world counts, and can save a selected
state/history, public action prefix and sampler RNG before entering search.
Solitaire has no separate runtime chance transitions in this path. JSON fixtures
contain hidden state and stay in local diagnostic directories, outside browser
exports. Interrupted calls retain censored time instead of being misclassified
as game overhead. Incomplete runs receive no invented reward or scorecard.

Replay reconstructs state/history from the prefix, checks sampled-world hashes,
checks restoration/legality and reports current source identity. Fixed-work
replay can reproduce a decision; timed replay is a separate experiment. AlphaBeta
transpositions are local to each search. The process-wide Solitaire helper LRU
is not captured, so cache warmth and replay latency can differ.

The frozen diagnostic used deal 20260929, depth two, one/eight worlds. Unlimited
prefixes stop at 30 decisions; bounded variants use 10 ms per inner search and
complete the deal. Prefix checkpoints are at turn 20 and full-deal checkpoints
at turn 60. No run was extended based on its result.

| Variant | Result | Decisions | Total s | Mean / p95 / max ms | Inner timeouts | Completed inner depths 0 / 1 / 2 |
|---|---|---:|---:|---|---:|---|
| 1 world, unlimited prefix | cutoff, no reward | 30 | 0.226 | 7.19 / 34.54 / 40.53 | 0/30 | 0 / 0 / 30 |
| 8 worlds, unlimited prefix | cutoff, no reward | 30 | 0.958 | 31.21 / 108.21 / 180.27 | 0/240 | 0 / 0 / 240 |
| 1 world, 10 ms inner | win, 52 foundation cards | 129 | 1.139 | 8.49 / 10.73 / 10.83 | 82/129 | 1 / 81 / 47 |
| 8 worlds, 10 ms inner | win, 52 foundation cards | 132 | 9.262 | 69.30 / 87.05 / 90.11 | 656/1056 | 77 / 579 / 400 |

Both completed variants had zero unevaluated legal fallbacks. Depth-zero counts
here are partially evaluated first iterations, not necessarily blind fallbacks.
The slowest decision accounted for under 1% of total decision time in each full
deal. Measured search totals were 1.095 s and 9.147 s; remaining game/logging time
was 0.044 s and 0.115 s. The eight-world 90 ms maximum exceeds the nominal 80 ms
sum: a soft limit is not a hard move deadline. One successful diagnostic deal is
not a strength baseline. The original long unlimited run was **not reproduced**;
no Solitaire algorithmic speedup or original-slowdown fix is claimed.

Artifacts: `solitaire-manifest.json` and local hidden fixtures/logs under
`.codex_tmp/performance-solitaire/`. Regression tests inject deadlines, cancellation
and one-slow-versus-many-cheap calls through the actual timing runner, without
machine-specific timing assertions.

Same-prepared-state verification additionally replayed turns 20 and 60 with
one/eight worlds, both with and without cProfile, four repetitions, and explicitly
cleared/warmed tableau-sequence helper caches. Fixed-work choices and full state
restoration agreed across instrumentation/cache modes. Unprofiled median ms:
turn 20, 29.92/253.64 cold and 30.65/248.57 warm; turn 60, 5.73/48.01 cold and
6.15/47.57 warm (one/eight worlds). These matched states support the world-cost
explanation without dividing unrelated trajectories. The replay reports source
mismatch after later metadata/annotation edits; no claim of identical whole-tree
revision is made. Artifacts: `solitaire-prepared-manifest.json` and
`solitaire-prepared-comparison.json`.

## 4. Checkers investigation

The existing state-local cache is keyed by mutation version, invalidated by apply
and restored by undo. Audit counts distinguish cache hits, misses and capture
work. The candidate removed only the separate own-piece board scan from
`is_terminal`, leaving draw checks and legal generation unchanged. It was tested
as a local subclass of the preserved implementation, not installed in production.

The corrected v2 manifest contains 12 explicit/legally derived positions: opening,
eight-ply prefix, forced maximum multi-capture, flying king, promotion, two
no-move terminals, draw-clock/repetition/deadline variants and other-side-to-move.
The unused first manifest is preserved; its synthetic blocked-man fixture was
replaced before measurement by a reachable board-edge blockage.

Differential checks matched complete action order, codec IDs/round trips,
rewards/termination, exact depth-four root scores, chosen moves, nodes, state and
history restoration, held cached lists and branch A/undo/branch B. Independent
rule fixtures remain in the permanent test suite.

16 unprofiled paired repetitions per cold/warm-root-cache mode, alternating
variant order after two excluded warmups:

| Root cache | Before aggregate median / p95 ms | Candidate median / p95 ms | Before/candidate MAD ms | Faster pairs |
|---|---|---|---|---|
| cold | 219.64 / 226.53 | 209.66 / 216.10 | 2.64 / 2.40 | 16/16 |
| warm | 225.84 / 263.10 | 213.37 / 238.76 | 2.58 / 4.59 | 15/16 |

The median reduction was about 4.54% cold and 5.52% warm. The frozen retention
rule required at least 5% in **both** modes, at least 75% winning pairs and no
material per-position regression. The cold result missed that threshold; no
production optimization is retained and no extra repetitions were added to
chase a pass. The audit found no broken-cache defect. This is a rejected modest
optimization, not a guaranteed speedup. Root-cache labels do not claim every
recursive child cache is warm.

Artifacts: `checkers-manifest-v2.json`, `checkers-audit.json`,
`checkers-timings.json`; local helper `.codex_tmp/checkers_followup.py`.

## 5. Odin investigation

Four historical diagnostic cases were frozen before execution: seeds/seats
20270929/0 (AlphaBeta success), 20270929/1 (both search baselines lost),
20270932/0 and 20270934/1 (AlphaBeta lost, historical timed MCTS succeeded).
They span both seats and successes as well as failures. These are three distinct
seeds selected for diagnosis, not four independent held-out strength samples.
Each of five models played the same unchanged code-default heuristic opponent.
All 20 new games terminated cleanly. Timed policies need not reproduce historical
choices; fast MCTS did not reproduce every historical win.

| Model | Actual configured workload | Selected-case rewards | Mean / p95 ms |
|---|---|---|---|
| AlphaBeta | depth 3, MaxN beam 12, 8 outer worlds, no deadline | 1, 0, 0, 0 | 104.07 / 393.23 |
| Belief AlphaBeta | depth 3, 2 internal worlds, risk penalty 0.25, no outer wrapper/deadline | 0, 0, 0, 0 | 26.29 / 102.65 |
| Fast MCTS | 25 ms per inner search, 8 outer worlds, rollout base 8, adaptive stopping | 0, 0, 0, 1 | 176.11 / 212.32 |
| IS-PUCT diagnostic | at most 50 iterations and 25 ms, internal particles, rollout base 8, persistent information-set tree | 1, 0, 1, 1 | 20.66 / 27.56 |
| Heuristic | guarded policy, 8 outer worlds | 1, 0, 0, 1 | 1.40 / 3.09 |

These budgets are intentionally explicit, **not equal-cost**. Ordinary timed MCTS
uses its deadline instead of an iteration ceiling: its configured 50 is not a
50-simulation maximum. The traces recorded 121,915 MCTS simulations in 1,672
inner searches. AlphaBeta recorded 634,193 nodes in 1,440 inner searches; Belief
AlphaBeta recorded 128,150 nodes and 386 sampled worlds. Legacy IS-PUCT
`SearchStats.iterations` reports cumulative root visits (and configured fallback
counts for zero-work choices); its aggregate 14,099 must not be presented as
new simulations. Actual elapsed time, particle metadata and the iteration/time
caps are available, but exact incremental IS-PUCT work is not recoverable from
these legacy records. New resolved metadata labels this limitation. IS-PUCT's
actual policy is guarded; an initial metadata default said rules, corrected in
the implementation and documented here without rewriting the saved manifest.

Sixteen prepared states cover first choices, KEEP, later rounds and round
boundaries on the AlphaBeta traces. Fresh-agent comparisons preserve state/history,
repeat fixed-work AlphaBeta choices, and pass observation-preserving hidden-state
invariance for AlphaBeta, Belief AlphaBeta and heuristic. They are fresh-agent
probes, so IS-PUCT lacks the ongoing match's accumulated tree. Timed choices are
not asserted identical.

The competing hypotheses now have concrete evidence:

- **Voting:** 126/180 multi-choice AlphaBeta decisions and 189/209 fast-MCTS
  decisions split across sampled worlds. Every checked final action matched the
  documented majority/first-occurrence tie rule (zero aggregation mismatches).
  Frequent disagreement can affect quality, but does not prove voting is broken.
- **Round horizon/evaluation:** at seed 20270932, seat 0, turn 16, playing
  `(1,1),(4,1)` ends the round with penalties `[0,5]`. Depth-three AlphaBeta and
  Belief AlphaBeta instead choose PASS. One sampled-world root gives PLAY 0.225
  versus PASS 0.595, while immediate public board values are 0.600 versus 0.4275.
  The search crosses the next deal and evaluates partially dealt hands. This is
  a reproducible horizon-sensitive preference, not a reversed terminal reward.
  Other boundaries show high static values for empty hands during DEALING even
  after taking penalties. A phase-aware evaluation is a candidate follow-up,
  but its long-term benefit and interactions have not been validated.
- **Transitions/signs:** traced round penalties and terminal winners agree with
  lower-is-better scoring. Successful and unsuccessful fixed-work cases both
  replay; no rule-transition or evaluator-sign defect was established.
- **Rollouts:** sampled inner-call averages show roughly 97.5% fast-MCTS and
  96.9% IS-PUCT truncation, with mean rollout depths 9.19 and 8.82 after phase
  extensions. Odin's rollout action set includes KEEP, single-card PLAY and
  PASS, omitting combinations available to tree search. This limits rollout
  fidelity; these observations do not isolate its causal contribution to losses.

Conclusion: quality remains inconclusive, with round-boundary evaluation/horizon
and rollout fidelity as supported follow-up hypotheses. The selected cases do
not justify a default-agent change, blanket tuning or aggregation rewrite.
No Odin production policy was changed, so no candidate-policy holdout tournament
was run. The heuristic reference and untouched evaluation deals are retained.

Artifacts: `odin-manifest.json`, `odin-results.jsonl`, `odin-summary.json`,
`odin-analysis.json`. Detailed local traces/prepared states are under
`.codex_tmp/performance-odin-20260929/`; helper `.codex_tmp/odin_diagnostic.py`.

## Integration acceptance

| Check | Result |
|---|---|
| Full Python coverage suite | 838 passed, 13 skipped; 87.49% over engine/agents/algorithms/games, above the 85% gate |
| JavaScript suite | 52 passed |
| Post-cleanup targeted suite | 152 passed across profiling, Kingdomino, Solitaire and Checkers |
| Final Kingdomino hook compatibility check | 50 passed after matching the base hook's `action_context` keyword |
| Correctness Ruff and whitespace | Passed |
| Full configured Ruff versus preserved source | 733 findings before and after; no added findings |
| Mypy versus preserved source, Python 3.12 target | 56 errors in 23 files before and after; no added findings |
| Final installed wheel outside checkout | Six game payloads, UI routes/assets, configuration precedence, multiplayer profiling and Solitaire checkpoint/replay passed |

Twelve skips are chance-node cases in deterministic games; one Schotten random
trace did not reach CLAIM. The full suite exercised the actual installed CPU
PyTorch learning paths. These counts do not claim that lint/type debt is clean.
Default Mypy uses the project's Python 3.11 target and cannot parse the installed
NumPy stubs in this environment. Both before/after comparisons used
`--python-version 3.12 --no-incremental`; no default-target pass is claimed.
Checkers production generation/encoding was unchanged, so the standalone codec
stress run was not repeated. The 12-position audit checked action/codec order,
history, undo and exact fixed-depth behavior.

The final wheel was built from a fresh isolated source stage, installed into a
separate target and exercised with Python `-I` from an external temporary
directory; import origins were asserted against the installed target. Its
SHA-256 is `65dc7b2664fccfc854a5b3d3ffe005a60bf12bd123c9e4d1888756e020a4369e`.
The user's existing build directories and package metadata were not used as
build output. Snapshot comparison confirms only the intended 19 existing source,
test and documentation files changed among the 380 preserved files; bundled
and local configurations remain unchanged. New diagnostic modules/tests and
the report are additive. Existing historical results were not overwritten.

Logs under `.codex_tmp/`: `performance-integration-pytest.log`,
`performance-integration-js.log`, `performance-final-targeted.log`,
`performance-wheel-final.log`, `performance-wheel-final.json`,
`performance-ruff-final.json` and `performance-mypy-current-py312.log`.

All four planned implementation/investigation steps now have engineering and
experimental records. Remaining research is the unreproduced unlimited
Solitaire slowdown, its missing strength baselines, and Odin's unresolved
horizon/rollout hypotheses. Dashboard/reconnect/privacy manual acceptance
remains separate. No leaderboard reset, configuration promotion, deployment or
dashboard redesign was performed.

The subsequent [1 October Odin experiment](odin-solution-experiments-2026-10-01.md)
tested these hypotheses and implemented validated two-player search improvements.
This report retains the original September findings and their limitations.
