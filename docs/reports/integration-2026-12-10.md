# Integration results, 10 December 2026

The [regression report](implementation-progress-2026-12-09.md) describes the
individual fixes. The [source inventory](implementation-source-manifest-2026-12-10.json)
records the files used for this run, excluding the manifest itself. See
[validation](../VALIDATION.md) for later browser and release checks.

## Automated gates

Windows 11; CPython 3.12.13 in the `game-engine` environment; Node 22.14.0.
The full command used pytest with coverage for engine/agents/algorithms/games,
an 85% threshold, explicit scratch cache/temp directories and `-q -rs`.
It passed **1,043 tests**, skipped **17**, and measured **89.27% coverage**.
The sixteen deterministic-game chance checks are inapplicable; the other skip
is a seed-specific claim not reached within the old test's 30-play window.
New saved Schotten progression and winning-claim regressions execute separately.

Ruff lint/format and Mypy on 232 runtime files pass. The focused real CPU RL,
data, scoring and acceptance selection passed 105 tests; subsequent seed and
generation-manifest changes passed another 26 focused checks. Final nullable
PIMC diagnostics passed 33 generic/aggregation checks, and all ten checkpoint
evaluation regressions pass, including malformed tensors and a distinct Torch
seed. The saved winning trace passes in the 51-case Solitaire variant suite.
The final seat-forfeit payoff follow-up passes 48 engine/error/scoring/benchmark
checks. Full-suite counts above identify the recorded run; these later focused
checks cover the closing metadata and error-path changes.
Tests retain
actual failures and caps, rather than dropping those cases from denominators.

Verified clean exports retain both npm inputs before installation. Fresh
`npm ci` installs 39 locked packages; 25 JavaScript syntax checks and 60 JS
tests pass. The wheel installs in an empty
venv, passes `pip check`, and runs `tests/wheel_smoke.py` outside the source
tree with no repository PYTHONPATH. Seven game keys, both Solitaire variants,
the 32-position holdout asset, UI files/routes and default precedence pass.
Installed CLI random games pass for every game key.
The final wheel verification compares all 262 installed source/assets files
with both its export manifest and the working source. A separate empty editable
environment passes dependency checks and resolves CLI entry points to the export.

## Independent rules

Fresh probes import explicit source exports, not the old frozen review source.
The final repeat imports `.codex_tmp/verified-20261210/candidate`; its manifest
digest is `487c0c5420647257b4f852995f57866b7eed41e6b7887b2958f176dccac21fba`.
The original probes are under `.codex_tmp/integration-20261209/`; the final
`rules.log`, `flow.log` and `draughts.log` retain the same measured counts.

| Domain | Checked cases | Result |
| --- | ---: | --- |
| Four-in-a-Row reachable 4×4 states | 161,029 | no mismatch |
| Standard Four-in-a-Row through ply 8 | 261,234 | no mismatch |
| Schotten formations / reduced claim proofs / ownership arrangements | 24,804 / 41,664 / 19,319 | no mismatch |
| Odin hands × table cases | 7,154 | no mismatch |
| Odin complete games / scored hands | 240 / 1,541 | no mismatch |
| Kingdomino board/tile placement sets | 8,268 | generator and validator agree |
| Kingdomino complete flow games | 24 | no mismatch |
| Solitaire positions against King-only oracle | 75,862 | no extra moves |
| Checkers two-piece / larger sampled positions | 17,690 / 12,000 | no mismatch |

Kingdomino's placement count and Odin's scored-hand count differ from the old
review because setup and progression changed; they are measured domains, not
minimum target counts. The Checkers separate capture-clock interpretation is
preserved. Equivalent physical capture routes remain one search successor.

## Learning and artifacts

The real Four-in-a-Row generation CLI produced 84 examples from seed 19.
One CPU epoch used 70 training and 14 validation rows. The frozen final set has
32 groups and digest
`800ab7ffe80c926a295297ad7e1562d34bfe5fd5a16b71f40a263a0151c7d39b`.
The new checkpoint passes independence checks and scores 5/32 on that final set.
This is pipeline validation, not a promotion recommendation. Schotten's real
belief-teacher CLI produced 196 examples from two seeded games with no skips
and trained one CPU epoch through the shared validator.

Current artifacts record rule/codec, teacher, seed, split and metric identities.
Generation manifests retain all episode streams and the JSONL digest. New
checkpoints retain configuration, dataset digests, group counts/digests and
actual training/validation keys. Missing historical ancestry remains unknown;
new sidecars are never fabricated for old checkpoints.

## Historical campaign inventory

All fresh results are descriptive comparisons on archived settings under
corrected rules. They are not literal reward replications or new strength
confirmation. Time-budgeted searches ran on a shared host; no isolated latency
gate or speedup claim is made. Frozen settings, cases, module paths, source
manifests, results and partial work are retained in ignored scratch.

- September baseline: **16 scorecards, all 730 case assignments** match the old
  seed/opponent/opening/seat inventory. The Solitaire registry key now denotes
  classic Klondike; the archived score used the legacy variant. Compare rules
  identities before interpreting reward changes.
- Four-in-a-Row RL: **14 scorecards, all 1,024 assignments**, available checkpoint
  hashes verified. These remain historical diagnostics with unknown original
  training ancestry and cannot justify independent promotion. Raw outcomes agree
  on 814/1,024 assignments; disagreement is not a new training comparison.
- Atlas: **1,000 unique expected IDs**, **480 interventions**, all clean; all
  turn counts agree with the archive, 340 winners agree, and zero complete
  reward vectors agree across reward/rules versions. The archived SQLite hash
  is `a6852cca383b642df4e51d2fa130885e16511c2048a0c12b8c63ddd70de2ccb5`.
- Kingdomino: **208 controlled games and 12 release pilots**, all clean.
  Both arms use corrected rules. The control pins the old evaluator and
  absence of the SELECT placement hook; current generic search/guards remain
  common to both arms. Bonused 5×5 rules are explicit. This is not a new
  competent-opponent, all-seat strength campaign.
- Odin diagnostics: **20 games**, all clean, using the archived four cases and
  five diagnostic model configurations on corrected rules.
- Odin frozen components: **212/212 expected cases**, all clean and complete.
  Both policies use corrected rules and current search. Archived evaluator,
  rollout action generation and injected policy components are pinned. The
  original confirmation schedule has 16 matched independent deals per family;
  descriptive paired gains are 0.250 [0.0625, 0.4375] for penalty AlphaBeta and
  0.375 [0.1875, 0.5625] for combined MCTS. Intervals use 2,000 seed-block
  bootstrap samples, seed 42. These previously inspected blocks are not fresh
  confirmation for a new default. Per-hand penalties and final scores are kept.
- Archive arithmetic: **144 reports, 5,330 raw rows, 313 raw cells**, no rollup
  mismatch. All raw rows lack clean status. Of 283 two-model cells, none has a
  per-cell source fingerprint and 107 use a retired model key. Those facts stay
  unknown; a similarly named current model is a different treatment.

Both-variant Solitaire references are complete: **60/60 expected cases**,
60 clean executions, 55 completed games and five internal caps. Each row keeps
decisions, reported nodes/iterations, physical worlds, elapsed work and reason.
MCTS deadline-stop status was absent from measured inner metadata; its hit count
is unknown, not reconstructed as zero. Current PIMC outputs preserve absent
cutoff flags as null and count missing node counters.

| Variant | Policy | Wins / 10 | Internal caps |
| --- | --- | ---: | ---: |
| classic Klondike | heuristic | 1 | 0 |
| classic Klondike | AlphaBeta depth 2 | 0 | 3 |
| classic Klondike | fast MCTS | 0 | 1 |
| legacy any-rank | heuristic | 5 | 0 |
| legacy any-rank | AlphaBeta depth 2 | 6 | 1 |
| legacy any-rank | fast MCTS | 0 | 0 |

The seed-20260937 legacy heuristic witness wins in 129 legal actions, including
eight non-King tableau moves into empty columns. Its compact initial state and
action codes are retained in `tests/fixtures/solitaire_legacy_winning.json` and
replayed through production restore/codec/apply. AlphaBeta on that same legacy
deal reaches exactly 1,000 turns with reason `max_turns_exceeded`, reward zero
and clean execution; it remains a cap, not evidence of unsolvability.

The **24-case UI schedule** is complete. Four reference AlphaBeta cases use
their archived untimed budget; the bounded/holdout cases use the 25ms-per-inner,
four-world budget. Twenty already-executed cases with matching settings are
reused with verified record hashes; four untimed reference cases were rerun.
The reference arm has one external soft cutoff. The bounded 4/4 and holdout 8/8
cases pass their observed 150ms-p95/250ms-max gates; largest observed p95 is
105.22ms and maximum call is 140.09ms. These are shared-host observations, not
isolated hardware or strength claims.

All expected IDs, counts, duplicates, attrition and paired intervals are audited
in `.codex_tmp/release-20261209/audit.json` and `pilot-audit.json`. No scheduled
case is missing. Interrupted attempts remain separate: the first Solitaire
harness used depth 3; its replacement uses archived depth 2. An initial Odin
attempt used current policy hooks; the replacement pins the archived components.
Neither abandoned attempt substitutes for required cases. A resumed worker-count
change from one to two is recorded; the original harness was recovered and
verified against its pre-run hash. Candidate runtime, cases and seed roles stayed
fixed. Clock-budgeted outputs need not reproduce bit for bit across scheduling.

Kingdomino's placement probe alternates six A/B pairs on the same corrected
seed-0 position with 24 legal actions and 500 apply/undo pairs per run. Emulated
reviewed membership validation performs 500 legal-list enumerations; direct
validation performs zero. Median measured batches are 48.53ms and 8.34ms,
respectively. Agent jobs were idle; the user desktop was not controlled, so no
isolated speedup claim is made. The final assertion and exact undo agree in
every run. Evidence and the pre-run manifest are `placement-cost*.json`.
