# Odin evaluation and rollout experiments — 1 October 2026

This follow-up tests the hypotheses from the
[September investigation](performance-followup-2026-09-30.md). Cases, variants,
budgets, opponent behavior, selection and confirmation gates were frozen before
measurement. The original manifest and its v2 JSON-normalization correction are
retained in `artifacts/odin-solution-20260930/`. The correction preceded all search
measurements and did not change cases or policies. Current source/configuration
is preserved under `.codex_tmp/odin-solution-20260930/source-before/`.

## Mechanism evidence

The original Odin evaluator has no dealing-phase distinction. It values an empty
hand as excellent card count/uniformity, even while new hands are being dealt.
Accumulated penalties also have a much smaller marginal scale than remaining
cards: in two-player play the default score term contributes 0.005 per point of
relative score, versus 0.08 per card of relative hand size. This makes crossing
from current-round hand advantage into recorded penalties inconsistent.

At historical seed 20270932, seat 0, turn 16, PLAY of `(1,1),(4,1)` ends the round
with penalties `[0,5]`. Exact depth-three, eight-world root probes give:

| Evaluator | First-world PLAY value | PASS value | Final sampled-world vote |
|---|---:|---:|---|
| Original | 0.225 | 0.595 | PASS |
| Neutral dealing hand features only | 0.025 | 0.3475 | PASS |
| Neutral dealing plus consistent penalty scale | 0.400 | 0.3475 | PLAY |

Neutralizing the temporary empty hands alone does not resolve this case. The
penalty-aware candidate keeps existing normal-play hand features, replaces the
old cumulative-score component with opponent-average penalty advantage at the
existing card-count scale (0.40 / 5), and ignores partial hand features during
DEALING. It clamps to the existing heuristic range and preserves terminal values.
Its coefficient was derived from the existing card feature, not fitted to wins.

The original player's value changes from 0.600 to 0.120, 0.200 and -0.1425 across
the first three dealt cards, although the recorded score stays `[0,5]`. The
penalty-aware value stays 0.400 throughout DEALING. This candidate deliberately
uses a neutral future-hand estimate; it does not calculate an exact expected
value of the completed deal.

Sixteen prepared historical states passed full restoration and fixed-work
observation-preserving hidden-state invariance. Dealing neutrality changed two
choices; the penalty-aware candidate changed three. A separate explicitly
sparse-four-outcome depth sweep selects the round-ending PLAY for the penalty
candidate at depths two through four, while the original continues to PASS.
These are diagnosis states, not independent strength samples or a proof that
every changed choice is optimal.

The boundary profiler counted 45,872 DEALING leaf evaluations and 98 normal-play
evaluations. Original/penalty probes used the same search shape. Instrumented
elapsed times were 1.230 / 0.523 seconds; evaluation dominated the original
profile. This single instrumented comparison is not a general latency estimate.

Odin's original rollout action set cannot answer a multi-card table with a
combination. Across the four original AlphaBeta match traces, 77 of 118 decisions
on multi-card tables had a legal combination response, but the rollout action
set contained only PASS. Eight full-hand round-winning combinations were also
absent from those rollout sets. These counts concern traced match states, rather
than independently sampled rollouts.

The response candidate changes only multi-card-table rollout decisions: it ranks
the complete legal response set using the existing public-information policy
priors, with the same 10% top-three exploration convention. Other phases and
single-card tables retain the original rollout policy. It changes both response
availability and ranking on those states; their separate contributions are not
identified by this experiment.

## Frozen development comparison

All seven variants played four historical diagnosis cases and both seats on four
new development deals (84 games total). All games terminated cleanly. Selection
used only the four new deals, with seats averaged within each deal; historical
cases did not select candidates. Opponents used the preserved code-default
guarded heuristic and eight determinization worlds throughout.

| Variant | New-development mean reward | All-development mean decision / p95 ms |
|---|---:|---:|
| AlphaBeta original | 0.250 | 109.30 / 421.36 |
| AlphaBeta neutral dealing | 0.250 | 87.85 / 398.66 |
| AlphaBeta penalty-aware | 0.375 | 100.03 / 432.88 |
| Fast MCTS original | 0.125 | 171.12 / 212.12 |
| Fast MCTS penalty-aware | 0.500 | 177.08 / 215.11 |
| Fast MCTS combination responses | 0.375 | 177.18 / 211.73 |
| Fast MCTS both changes | 0.625 | 175.41 / 211.37 |

AlphaBeta used depth three, MaxN beam 12, exact chance enumeration and eight outer
worlds. Fast MCTS used 25 ms per inner search, eight outer worlds, rollout depth
eight and adaptive stopping. Its deadline replaces the nominal iteration ceiling.
These families have different workloads and are not an equal-cost head-to-head
comparison. Search instrumentation retained statistics references; serialization
occurred outside decision timing. Capture overhead remains included.

Selection chose penalty-aware AlphaBeta and Fast MCTS with both changes. Four
independent development deals are exploratory evidence and cannot establish a
general improvement.

## Reserved confirmation and implementation acceptance

Confirmation completed on all 16 reserved independent deals, both seats,
for each selected candidate and its original family control (128 games total).
The frozen retention gate requires a strictly positive paired 95% deal-bootstrap
interval, all games clean, candidate mean latency at most 1.25 times control and
p95 at most 1.5 times control. The resampling schedule is 10,000 draws with seed
30800000. Cases will not be extended after seeing results.

All 128 games were clean, with no draws or excluded pairs. Together with the
84 development games, this experiment completed 212 clean games.

| Family | Control / candidate wins out of 32 | Mean reward difference, paired 95% interval | Control / candidate mean ms | Control / candidate p95 ms | Frozen gate |
|---|---|---|---|---|---|
| AlphaBeta | 4 / 10 | +0.1875 [0.03125, 0.34375] | 157.58 / 150.05 | 633.75 / 664.93 | Passed |
| Fast MCTS | 4 / 21 | +0.53125 [0.34375, 0.71875] | 171.81 / 179.10 | 217.08 / 218.28 | Passed |

Seats were averaged within each deal before bootstrap resampling. There are 16
independent deal blocks, not 32 independent observations. The intervals are
per-comparison percentile-bootstrap intervals, not simultaneous intervals or
guarantees of an effect under different opponents/budgets. Timed MCTS can differ
on a repeated run. No repetitions or extra cases were added to obtain a pass.

The evidence supports retaining both selected candidates for these two-player
conditions. AlphaBeta still lost 22/32 games against the heuristic reference;
its improvement does not resolve all Odin search-quality limitations. Fast MCTS
won 21/32 against the same reference, with about 4.2% extra mean decision cost.
This experiment does not establish a direct AlphaBeta-versus-MCTS ranking.

Production implementation uses the existing hooks:

- `games/odin/evaluation.py` adds `evaluate_search`, preserving the ordinary
  evaluator and its custom-weight behavior.
- `OdinGame.heuristic_fast` delegates to that search value; the existing
  `search_leaf_rewards` hook already shares it with truncated rollouts.
- `legal_actions_rollout` supplies complete responses on multi-card tables,
  and `rollout.py` ranks those responses with the tested public policy priors.
  Single-card tables retain the original policy. This does not make the rollout
  action set identical to the full rules action set at every phase/table size.

Production AlphaBeta and MCTS match the injected candidates on all 16 prepared
states at fixed work: chosen actions, per-world root scores and node/simulation
counts agree. MCTS additionally passed observation-preserving hidden-state
invariance on those states. Full state restoration passed. These equality checks
use exact depth-three AlphaBeta and 50-iteration, untimed MCTS, not deadlines.
The original opponent evaluator, configurations, rules and codec are unchanged.
The shared hooks also reach Belief AlphaBeta/IS-PUCT; their contracts are tested,
but their strength was not independently confirmed here.

Integration acceptance: 129 targeted tests passed; the full suite passed **851
tests with 13 skips and 87.70% coverage**, above the 85% gate. **52 JavaScript tests passed**.
Correctness Ruff and whitespace passed. Full Ruff remains 733 findings; Mypy
remains 56 errors in 23 files with no added findings against 30 September. Mypy
used the Python 3.12 target because the configured 3.11 target cannot parse the
installed NumPy stubs. Known static debt is not a clean lint/type result.

The final isolated wheel passed outside the checkout: six game/UI payloads,
assets/routes/configuration precedence, profiling and Solitaire replay, plus
Odin search-phase values and a legal combination response. Wheel SHA-256:
`6c21c508d658e81b4af833443cee77f5e453424db6dfdc093864a15d597f476b`.
Logs are `.codex_tmp/odin-solution-integration.log`, `odin-solution-targeted.log`,
`odin-solution-js.log`, `odin-solution-ruff.json`, `odin-solution-mypy.log`,
`odin-production-equivalence.log`, `odin-ab-production-equivalence.log` and
`odin-solution-wheel.log` under `.codex_tmp`.

Remaining work should test other budgets/player counts and opponents, improve
AlphaBeta beyond its remaining losses, and measure Belief/IS-PUCT separately.
The one-round neutral estimate and sparse-horizon diagnosis remain approximate.
No tuning configuration or default budget was promoted or replaced.

Raw manifests, result streams and summaries are under
`artifacts/odin-solution-20260930/`. Hidden prepared states, complete local
diagnostic details and profiles remain under `.codex_tmp/odin-solution-20260930/`.
The frozen helper is `.codex_tmp/odin_solution_experiments.py`; its source and
hash are recorded in the manifest. Its runtime-source guard deliberately rejects
rerunning controls in the modified production checkout. The preserved snapshot's
195-file runtime fingerprint matches the frozen manifest. For reproduction,
use that snapshot with the frozen helper and fresh output directories; retain
the frozen schedule and manifest identity. CMD modes are `probes`, `development`
and `confirmation`; result streams use exclusive creation and must not overwrite
the completed experiment.
