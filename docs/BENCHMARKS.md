# Agent benchmarking and heuristic tuning

Run these examples from the repository root after [installation](../README.md#quick-start).
Give each experiment its own output path. Record the game variant, opponent
configuration, seeds and search budget with the results.

## Choosing a budget

Scoring and profiling default to `tournament`, the [browser playing
profile](../ARCHITECTURE.md#playing-profiles). Operators can still request
`tiny`, `default` or `strong`. Each of these experiments uses one outer
world unless `--pimc-worlds` is supplied. The fair benchmark matrix keeps
these three experiments as its default set. Select the playing profile with

```bash
python -m cli.fair_benchmark_search --matrix --matrix-games four_in_a_row --models heuristic --profiles tournament --matrix-games-per-cell 1 --seed 19
```

Compare effective settings in the report, especially game rules, sampling,
rollout policy, search limits and tree reuse. Older tournament runs used
300 MCTS iterations and one outer world. Reusing the same profile name
alone does not reproduce those runs. The Python scoring and benchmark helpers
have dropped the unused `rl_checkpoint_dir` keyword. The CLI accepts
`--rl-checkpoint-dir` for old scripts and warns that it has no effect.
Use `gt-score-rl-checkpoint` to evaluate a neural checkpoint.

For both MCTS models, the profiler and benchmark request tree reuse with
`tournament` and disable it with `tiny`, `default` and `strong`. The profiler
accepts `--reuse-tree` to reproduce its earlier behavior or `--no-reuse-tree`
to measure fresh searches. Saved profiler requests without `reuse_tree`
retain the earlier setting. Reuse still requires a safe search root.

A profiler run with status `capped` retains its timings and termination reason.
It has no winner or scored rewards. Include only runs with
`metadata.strength_result` set to true in strength comparisons.

## Baseline scorecards

Start with a small operational check:

```bat
python -m cli.score_agents --game four_in_a_row --candidate heuristic --opponents random mcts_trunc_8_fast --suite smoke --profile tiny --opening-suite standard --games-per-opponent 1 --seed 123 --output-json artifacts/heuristic-4ir-smoke.json
```

Then use a stronger, separately seeded comparison when measuring strength:

```bat
python -m cli.score_agents --game four_in_a_row --candidate heuristic --opponents random mcts_trunc_8_fast alphabeta --suite promotion --profile default --opening-suite standard --games-per-opponent 2 --seed 2000 --output-json artifacts/heuristic-4ir-baseline.json
```

The `promotion` suite chooses evaluation policy; this command does not promote
weights by itself. Inspect promotion eligibility and gates in the scorecard.
`tiny` is smoke-only. Preserve source/configuration identity, seeds, openings,
budgets and hardware with strength, clean-game rate and mean/p95 latency.
Do not interpret a small sampled win rate as a demonstrated improvement.

For Kingdomino and Odin, select the player count with `--num-players`. The
scorer rotates the candidate through every seat. A tie for first gives draw
credit only to the leaders. With fixed openings, `--games-per-opponent`
repeats each opening case.

Solitaire uses seeded deals with a single agent. Report the rules variant,
wins, clean losses, internal turn caps and external cutoffs. The descriptive
score includes a loss for each cutoff. The scorecard records these games
under `failed_or_capped` and excludes them from promotion evidence. The [historical
baseline](reports/baseline-review-2026-09-29.md) documents incomplete runs
and differences in the original profiler budgets.

## Bounded tuning trial

After saving a baseline, test the optimization workflow on one game:

```bat
python -m cli.tune_heuristic --game four_in_a_row --opponent heuristic --seat-swap --generations 3 --population 8 --games-per-eval 10 --validation-games 20 --validation-seed 9000 --seed 123 --workers 2 --config-dir artifacts/tuning-trial/configs --log-dir artifacts/tuning-trial/logs --skip-best-promotion
```

The tuner saves the candidate and validation results in the trial directories.
`--skip-best-promotion` leaves the incumbent in place. The match seed also
seeds stochastic opponents. With fixed work, changing the worker count
should preserve the evaluated positions and fitness history.

In outcome-aware Solitaire tuning, only clean losses earn progress credit.
Wins receive the terminal reward and any configured speed bonus. The tuner
scores turn caps and other aborts separately. Check that validation seeds
remain disjoint from all training and selection seeds.

Compare a candidate against the existing heuristic and suitable search agents
on held-out seeds/openings. Keep settings equal for before/after comparisons.
Do not tune repeatedly against the final test set. Use the existing config
promotion workflow only after examining its supported options and a real
scorecard; `python -m cli.promote_heuristic_config --help` documents that entry point.

The public model key is `heuristic`; it selects promoted weights when present,
otherwise fallback weights. A `heuristic_tuned` construction helper still exists
internally, but it is not a public model-catalog choice. Local configurations
override bundled equivalents; explicit custom directories must contain valid
configuration when loading an agent.

## What to optimize

Start with evaluator weights or a measured hotspot. Change one variable group,
retain the prior baseline, then compare on independent evidence. Profile before
adding caches or new interfaces. Review [Solitaire's historical track](archive/documentation-2026-09-28/TRACK.md)
before repeating rejected optimizations; its old timings are not current benchmarks.

Use [Strategy Atlas](../STRATEGY.md) for spatial/decision evidence and
[RL.md](../RL.md) for supervised datasets, checkpoint scoring and self-play
criteria. Neither more dashboard charts nor a larger neural model substitutes
for valid evaluation data.


## Reproducible profiling and bounded AlphaBeta

The [follow-up evidence](reports/performance-followup-2026-09-30.md) records the
implemented contracts and measured results. Profiling defaults to one outer
world; use eight explicitly when matching the original baseline workload:

```bat
python -m cli.profile_search_agents --games odin kingdomino --models alphabeta mcts_trunc_8_fast --profile default --pimc-worlds 8 --max-model-moves 10 --seed 20260929 --output-json artifacts/profile-matched-new.json
python -m cli.profile_search_agents --games kingdomino odin --models heuristic --num-players 3 --pimc-worlds 8 --max-model-moves 10 --seed 20260929 --output-json artifacts/profile-three-player-new.json
python -m cli.score_agents --game solitaire --candidate alphabeta --suite fast --profile default --pimc-worlds 8 --alphabeta-time-limit-sec 0.01 --games-per-opponent 1 --seed 20260929 --output-json artifacts/solitaire-bounded-new.json
```

`--num-players` must be supported by every selected game. Stable deal/chance/seat
seeds are independent of profile matrix ordering, and agents are fresh per case.
The model occupies only one seat; profile rewards are not seat-balanced strength
evidence. Bounded cutoffs have no reward, and real errors make the batch exit
nonzero after saving available records. JSON remains additive and old files
remain readable. Use new output names to preserve prior runs.

Both scoring and profiling accept `--alphabeta-time-limit-sec`. The playing
profile already sets 25 ms for each inner AlphaBeta search in both Solitaire
variants. The flag overrides the inner AlphaBeta deadline
cooperatively, including ordinary AlphaBeta opponents in scoring. It does not
cap Belief AlphaBeta or MCTS. Eight worlds multiply cost; helper work can overrun
a soft deadline. Completed depth and fallback frequency matter for quality.
Timed MCTS can select differently under cProfile. Its deadline replaces the
nominal iteration cap; IS-PUCT stops at its iteration or time cap. Legacy
IS-PUCT search-stat iterations count cumulative root visits (or a configured
fallback), not necessarily this decision's completed simulations. Metadata labels
these distinctions and effective action policy, rollout depth and tree reuse.

For a single local diagnostic with start/finish logs and a pre-search checkpoint:

```bat
python -m cli.diagnose_solitaire --seed 20260929 --pimc-worlds 8 --alphabeta-time-limit-sec 0.01 --max-run-sec 180 --capture-turn 60 --output-dir artifacts/solitaire-diagnostic-new
python -m cli.diagnose_solitaire --replay artifacts/solitaire-diagnostic-new/checkpoint.json
```

A diagnostic directory must be fresh. `--max-run-sec` is checked between calls,
not a hard interruption mechanism. Checkpoints contain hidden state and sampler
RNG and must stay local; they are not public exports. Replay defaults to fixed
work (unlimited depth-two search), reports source identity, and does not restore
process-wide helper cache warmth. Passing a replay time limit creates a distinct
timed probe. Neither a cutoff nor interruption invents a completed scorecard.

Kingdomino SELECT now estimates the best current legal placement of the visible
tile. It preserves custom evaluators and placement scoring, but does not jointly
plan pending tiles or fully price future draft order. This changes all ordinary
heuristic agents using the hook, so freeze opponent behavior in future trials;
Random was the unchanged control in the reported pilot. No weights were promoted.

## Interpreting current results

Score and matrix reports use metrics v3 and seed schedule v2. Each paired
case shares a deal and chance sequence across seat rotations. Agent streams
are derived by role and seat. The paired matrix also separates openings.
Keep the master seed, effective settings, role and case keys with the result.
Re-run earlier campaigns before comparing intervals under this schedule.

Count every attempt. A cap, whether internal or external, is ineligible.
A failed decision records its seat and raw rewards. Setup failures have
no failed seat. Neither awards a win. Serial and parallel tournaments use
the same separate streams for deals and seat-specific agents, including
agents with evaluator overrides. Descriptive loss penalties and genuine illegal-action forfeits
are separate. Only complete eligible rotations enter paired gains. Bootstrap
the independent deals together with their repeated observations.

Heuristic tuning records the fitness stride and derives separate validation
and promotion deals. Four-in-a-Row reserves the empty board for fitness,
the center reply for validation and eight other starts for final comparison.
Checkers currently lacks enough independent deterministic starts for
automatic promotion. Repeated copies of one start cannot fill that gap.
The default promotion suite compares against a measured incumbent or
built-in weights on 64 stochastic deals with complete rotations or matched
solo games. Use the original tuning seed. Publication requires a complete
integer tuning-v2 schedule and disjoint reserved deals. A missing schedule
or changed seed permits diagnostics only. Historical four-deal comparisons
cannot authorize publication.

The bounded-pairs-v3 protocol averages all independent block gains including
ties. Competitive gains are rotation scores centered at 0.5. Solo gains
are paired differences in normalized scores. A two-sided 95% Hoeffding
interval uses range width 1 or 2 respectively. Require at least eight
nonzero blocks and a strictly positive lower bound. An unavailable interval
is inconclusive. Deterministic results describe the reserved opening suite.
Freeze the candidate before evaluation and never select or retry candidates
on the same final evidence.

The registry checks the candidate and incumbent under an exclusive
publication lock before replacing `best_model.json`. Inspect an abandoned
lock and any active writers before retrying after a crash.
