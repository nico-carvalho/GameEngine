# Dashboard cleanup, Solitaire latency and Kingdomino follow-up

The active dashboard catalog now contains only the user-selected
`dashboard-check-20260929-01`. Seven other campaign directories moved to
`artifacts/strategy_archive_20261001/`; the older archive, baseline results,
leaderboard and promoted configurations remain intact. A 349-file source/configuration
snapshot preceded implementation in `.codex_tmp/release-followup-20261001/`.

## Solitaire: reproduced cost and implemented changes

The actual UI factory uses depth two, all rule-legal actions, a local
transposition table and four sampled hidden worlds. The profiler found expensive
later positions with up to 64 legal moves. The generic algorithm dispatches
single-player games to maximization search, without adversarial alpha-beta
pruning. Several moderately expensive decisions can therefore accumulate into
a long deal; one individual move also exceeded three seconds.

A frozen four-deal diagnostic compared the actual UI AlphaBeta, heuristic and
fast MCTS factories. Each run allowed 1,000 decisions and a 60-second soft run
cap, checked between decisions. These are operation samples, not a strength
tournament. A setup-only helper failed before play; an earlier profiling pilot
perturbed sampler state and is excluded from the comparison. The retained
`solitaire-v2` traces contain no profiling calls during play.

| Seed | Unlimited AlphaBeta result | Decisions | p95 / maximum |
|---|---|---:|---:|
| 20260929 | Win, 60.17 s | 159 | 1,248 / 1,735 ms |
| 20260930 | Cutoff, 60.32 s; 13 foundations | 188 | 616 / 789 ms |
| 20261001 | Repetition loss, 4.21 s | 130 | 46 / 231 ms |
| 20261002 | Cutoff, 60.65 s; 40 foundations | 152 | 1,915 / 3,109 ms |

Profiling a prepared slow position showed substantial time in action-local
scoring: the search applied a child, evaluated it, undid it, then the scoring
hook applied it again to compute repetition and newly unlocked moves. The
existing scoring-context API now computes sibling information once and consumes
the already-applied child in single-player AlphaBeta. Games returning no context
retain the existing fallback. Chance transitions, evaluator, action order,
depth and transposition keys are unchanged.

Before retention, 23 prepared/generated positions were compared with the
preserved search implementation, four repetitions with alternating order.
Every root score, chosen action and node count matched; complete state/history
restoration passed. The three expensive samples improved by **22.5%, 19.5% and
23.7%**. Permanent regressions cover normal and repeated-position histories,
including the repetition-loss threshold and the fallback path.

The UI Solitaire AlphaBeta factory now supplies **25 ms per inner world** to
existing iterative deepening. Four worlds normally cost approximately 100 ms
when all searches exhaust their budget. This is cooperative, not a hard global
move deadline; action generation, scoring helpers and wrappers can overrun it.
CLI/scoring defaults remain explicit and unchanged.

On the same four diagnostic deals, the budgeted UI completed all games without
cutoff. Seed 20260929 won in **5.83 s, 112 decisions, p95 102 ms, maximum 105 ms**.
The other three games ended in repetition losses. Different timed trajectories
are expected; these results do not establish improved win rate.

Eight additional, predeclared usability deals (20261010–20261017) completed
without error/cutoff: **839 decisions, mean 31.6 ms, p95 102.2 ms, maximum
122.9 ms**, three wins and five repetition losses. All met the predeclared
per-deal p95 ≤150 ms / maximum ≤250 ms operational thresholds. No strength
control was run on these eight deals.

A search failure or repetition loss is **not a proof of an unwinnable deal**.
In particular, the heuristic lost seed 20260929 while AlphaBeta won it. This
implementation is a bounded policy, not a complete Klondike solvability solver.
Deeper specialized search, observable-state cycle avoidance and belief-aware
planning remain candidates for separate controlled quality experiments. Fast
MCTS lost three diagnostic deals and hit the time cap on the fourth; changing
algorithm names alone does not solve the quality problem.

Safe summaries/manifests and the fixed-work audit are in
`artifacts/release-followup-20261001/`. Hidden prepared states stay in ignored
local diagnostic directories, outside dashboard export.

## Kingdomino: current heuristic is a stronger reference

Twelve clean diagnostic games used six frozen cases: two independent two-player
deals with both seats, one three-player case and one four-player case. Search
used eight worlds; AlphaBeta had a 25 ms per-world budget at default depth,
fast MCTS retained its 25 ms per-world budget. Opponents used the **current**
guarded heuristic, including the corrected draft hook and existing configuration.
Model order alternated. A constructor mistake in the initial helper failed
before any game; the measured v2 pilot used the same frozen cases.

| Players | AlphaBeta | Fast MCTS |
|---|---:|---:|
| 2 | 2/4 wins | 1/4 wins |
| 3 | 0/1 | 1/1 |
| 4 | 0/1 | 0/1 |

This is too small for a strength ranking, and the two search agents did not
play head-to-head. The old results against a draft-blind heuristic cannot be
treated as strength evidence against today's reference. Mean decision times
ranged from 77–134 ms for AlphaBeta and 147–188 ms for fast MCTS, with p95 values
approximately 203–214 ms.

The next useful experiment should distinguish three remaining hypotheses:

1. Short search horizons stop before a drafted tile contributes to the board.
   Search leaf values could account for publicly committed, unplaced tiles.
2. The greedy draft hook estimates each tile on the current board. In two-player
   games, two kings can commit tiles that compete for the same useful spaces.
   Joint pending-tile placement estimates need hand-checked counterexamples.
3. A lower-numbered domino buys earlier choice next round. Its opportunity value
   should be tested separately from immediate crown/domain value.

Freeze opponents, budgets, player counts and independent deals before making
these changes. Use the corrected heuristic plus search opponents, rotate seats,
and keep development deals separate from confirmation. No additional Kingdomino
policy or weights were promoted in this follow-up.

## Dashboard, reconnect and privacy acceptance

The browser walkthrough verified the sole catalog entry, the 96-match / 48-
intervention full campaign, exploratory labels, charts, player/model/budget/phase
filters, missing single-model bias and recorded decision inspection. The
three-player heuristic/tournament/draft selection displayed 20 matches and
eight interventions. Rapid filtering resolved to the final requested scope.

Inspection found stale principal variations on historical forced moves: PIMC
skipped the inner agent and exposed its preceding search statistics. The wrapper
now clears statistics on every decision and records only searches actually run.
The catalog suppresses incompatible forced-move search evidence when reading old
captures, leaving the stored artifact unchanged. Regression tests cover both.

A local browser harness forced a WebSocket close without restarting the game.
The client reconnected with its in-memory owner token, accepted a human move and
AI response, and Undo returned to the preceding human decision. Refresh separately
returned to setup, as expected for an in-memory token. Real WebSocket regressions
verified Odin, Schotten Totten and Solitaire spectator redaction, inability to act
or undo, absence of an owner token in public state, and owner reconnect restoring
the same private state and legal actions. Earlier history/chance privacy and
disconnect-during-thinking regressions also remain in the suite.

**Browser acceptance is partial:** the embedded browser ignored the requested
390-pixel viewport (DOM width stayed 1,265 px) and did not deliver a file-download
event for the JSON export. Native narrow-screen layout and actual JSON/CSV
downloads/print preview therefore remain unverified. Automated export/scope,
empty/error and privacy regressions are evidence for those contracts, not a
substitute for the missing native browser checks. No human walkthrough is claimed.

## Code cleanup and verification

The configured Ruff findings fell from **733 to zero**. Cleanup modernized typing
imports/annotations, made `zip(strict=False)` preserve prior truncation behavior,
sorted imports and removed unused imports. Formatting passes across 239 included
files. The three strategy string enums preserve their existing display/format
behavior while using `StrEnum`.

The **56 core Mypy errors** were resolved with explicit types, evaluator import
aliases, nullable-tree annotations and existing invariant checks. The configured
core scope passes for Python 3.12 (84 source files); existing excluded modules
are not claimed to have comprehensive type coverage. The default 3.11 target
still cannot parse the installed Python-3.12 NumPy stubs. CI now uses its matrix
interpreter as the type target and enforces lint, formatting and core typing.
The remote matrix has not been run here.

The final integrated suite passed **866 tests with 13 skips and 87.77% coverage**;
all **52 JavaScript tests** passed. The installed wheel passed its smoke checks
outside the checkout. Detailed results are recorded in
[validation](../VALIDATION.md). Standalone Checkers codec stress passed all
10,000 sampled boards. No leaderboard reset, weight promotion or Git reset occurred.
