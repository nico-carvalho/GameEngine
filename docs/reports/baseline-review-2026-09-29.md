# Baseline and profiler review — 29 September 2026

Reviewed the user's pasted console log, 16 saved baseline JSON scorecards and
18 profiler records. This is a review of those runs, not a new tournament or
implementation change. A small Kingdomino diagnostic was run with conda Python
3.12.13 to investigate the observed weakness.

## Execution and evidence quality

- All 730 game records in the completed scorecards are clean, with no recorded
  error or abort reason. This validates those executions, not every rule state.
- Solitaire AlphaBeta was manually interrupted (`KeyboardInterrupt`), not
  reported as an engine exception or a loss. Its scorecard does not exist.
- Solitaire fast MCTS also has no saved baseline or execution result in the
  supplied log. The interrupted CMD loop apparently did not reach it. A short
  profiler result for that agent is not a completed strength baseline.
- The actual profiling command used `--profile default --max-model-moves 30`.
  All 18 profiles have no recorded error: six ended normally and twelve hit the
  intentional decision limit. Those `step_limit` cases are expected samples.
- Every baseline's `Gates: PASS` checks only `clean_game_rate`. All scorecards
  explicitly have `promotion_eligible: false`. No strength promotion passed.
- Most two-player opponent comparisons have 20 matches from 10 seeds with
  both candidate seats. 4IR has 40 per opponent from ten fixed openings,
  two repeats and two seats. These are paired/repeated observations, not that
  many independent experiments. Kingdomino/Odin were tested at two players only.

## Baseline measurements

Reward is average game reward (win=1, draw=0.5, loss=0), not always win rate.
Latency is unprofiled decision time from the scorecard, pooled across opponents.
The heuristic-versus-itself rows are controls, not evidence of an improvement.

| Game | Candidate | Games | Reward vs random | Reward vs heuristic | Mean ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|
| checkers | alphabeta | 40 | 1.000 | 1.000 | 374.22 | 1209.12 |
| checkers | heuristic | 40 | 1.000 | 0.500 | 61.83 | 173.06 |
| checkers | mcts_trunc_8_fast | 40 | 1.000 | 0.200 | 19.48 | 26.23 |
| four_in_a_row | alphabeta | 80 | 0.975 | 0.775 | 43.60 | 112.14 |
| four_in_a_row | heuristic | 80 | 0.975 | 0.500 | 0.29 | 0.50 |
| four_in_a_row | mcts_trunc_8_fast | 80 | 0.975 | 0.550 | 16.41 | 26.05 |
| kingdomino | alphabeta | 40 | 0.950 | 0.900 | 126.78 | 737.33 |
| kingdomino | heuristic | 40 | 0.250 | 0.500 | 4.71 | 18.91 |
| kingdomino | mcts_trunc_8_fast | 40 | 0.950 | 1.000 | 155.27 | 209.41 |
| odin | alphabeta | 40 | 1.000 | 0.150 | 133.16 | 482.65 |
| odin | heuristic | 40 | 1.000 | 0.500 | 1.58 | 3.32 |
| odin | mcts_trunc_8_fast | 40 | 1.000 | 0.150 | 178.93 | 216.88 |
| schotten_totten | alphabeta | 40 | 1.000 | 0.550 | 21.74 | 56.58 |
| schotten_totten | heuristic | 40 | 1.000 | 0.500 | 16.89 | 45.82 |
| schotten_totten | mcts_trunc_8_fast | 40 | 1.000 | 0.500 | 120.16 | 211.47 |
| solitaire | heuristic | 10 | — | — | 7.52 | 25.64 |

Solitaire heuristic won 5/10 seeded deals, with 7.52 ms mean and 25.64 ms p95.
Its ten completed games lasted 103–581 turns. No Solitaire search-agent win
rate can be inferred from the missing scorecards.

## Findings and interpretation

### 1. Kingdomino heuristic cannot distinguish draft choices — reproduced

The heuristic lost 15/20 games against random. Source inspection shows that
[the evaluator](../../games/kingdomino/evaluation.py) scores placed boards,
while a SELECT changes draft ownership/turn order rather than the board.
Kingdomino supplies no action-local draft adjustment to the generic heuristic.
[HeuristicAgent](../../agents/heuristic_agent.py) retains the first action on
equal scores.

A bounded seeded random trace (`20260929`, two players) examined every
multi-choice draft encountered: all **18/18** had identical scores across
available tiles, and the heuristic chose the first action **18/18** times.
The current configuration loader returns no promoted Kingdomino weights, so
the probe uses code defaults. This proves a draft-evaluation blind spot; it
does not attribute every observed loss to that one cause.

Repair tile-choice evaluation through an existing game-local heuristic hook,
accounting for visible tile utility/placement prospects and draft order. Add a
small discriminating fixture before retuning. Changing weights on exclusively
board-based features cannot distinguish these otherwise identical child boards.
This needs no new framework or change to legal moves.

### 2. Profiler and baseline budgets differ — confirmed in source

The baseline command uses eight determinization worlds. The profiler calls
`wrap_if_imperfect(..., num_worlds=TOURNAMENT.pimc_worlds)`, which is **one**,
regardless of its `--profile default` search setting. It has no CLI override
for that outer world count. Different seeds/trajectories, bounded prefixes,
cache effects and instrumentation add further differences.

This is why a 25 ms inner fast-MCTS limit can produce roughly 200 ms decisions
with eight sampled worlds. The limit is per inner search, not a global move
deadline. Reported baseline p95 values around 209–217 ms for hidden-information
games are consistent with this multiplication, not evidence of a broken timer.

Additionally, the profiler creates its Random opponent without passing a seed.
Each game/model receives a different derived seed, so these are not paired
model comparisons. Its JSON also lacks a complete effective configuration and
source/weights identity. Fix seeding and expose/record effective world counts
before precise before/after comparisons; keep existing output files unchanged.
See [profiling runner](../../experiments/search_profile_runner.py) and
[agent defaults](../../agents/defaults.py).

### 3. Solitaire AlphaBeta lacks a useful runtime bound for this batch

The scorer's AlphaBeta constructor supplies a depth but no time limit; the
agent's default time limit is None. `--max-turns 1000` caps a game, not one
decision. Solitaire's depth recommendation is already two, so repeating the
same run at the same settings is not the next diagnostic step.

The short profile took 0.095 seconds for 30 AlphaBeta decisions with one world
on a different deal. It therefore does not reproduce the interrupted full-game
eight-world workload. The interrupt stack was inside action-specific evaluation
and progress/sequence calculations, but one interrupt is not enough to identify
the dominant bottleneck. Capture the slow deal/state/turn and profile that
bounded decision. Expose an explicit search budget through the existing scorer
before another long batch; keep any timeout/partial-result labeling truthful.

### 4. Odin search is much more expensive and weaker in this sample

Both AlphaBeta and fast MCTS won only **3/20** against heuristic, despite each
winning 20/20 against random. Their mean times are 133/179 ms, versus 1.58 ms
for heuristic. The random opponent masks the weakness in the pooled 0.575 score.

This establishes a poor strength/cost tradeoff for the tested settings, not a
proven rules or scoring bug. Inspect losses and decision values, horizon effects,
rollout policy and determinization voting. Compare Belief AlphaBeta/IS-PUCT at
explicit comparable budgets before increasing generic search effort.

### 5. Strong results still have limited position coverage

Checkers AlphaBeta scored 20/20 against heuristic, but both agents are
deterministic from the same starting position: only two distinct
(reward, turns, candidate seat) combinations appear across those 20 records.
It is not evidence from twenty diverse Checkers positions. Add a fixed set of
legal varied positions before claiming a general strength margin.

4IR AlphaBeta's 0.775 reward against heuristic is promising across the opening
suite. Fast MCTS's 0.55, and Schotten AlphaBeta's 11/20 wins, are too limited
to establish a clear improvement. Heuristic remains a useful inexpensive
reference. Kingdomino fast MCTS and AlphaBeta both beat the tested heuristic,
but they were not evaluated head-to-head, so 1.00 versus 0.90 is not a ranking
between them.

## Profiler priorities

Cumulative percentages include child calls and overlap; do not sum them.
These samples locate work, not guaranteed optimization opportunities.

| Game | Observed hotspots | Priority |
|---|---|---|
| Checkers | AlphaBeta: legal actions ~55.5%, terminal checks ~62.8% cumulative; captures/quiet moves dominate. Baseline p95 is 1,209 ms. | First performance target: inspect repeated legal generation and cache validity without weakening capture rules. |
| Solitaire | AlphaBeta: action heuristic ~37.1%, position keys ~29.5%, progress calculations ~14.1%; fast MCTS rollout ~51%. | Reproduce the slow later-game state before optimizing the cheap opening sample. |
| Kingdomino | Legal placements/apply flow dominate heuristic/AlphaBeta; MCTS placement rollout is substantial. | Fix draft decision quality before tuning speed. |
| Odin | AlphaBeta evaluator ~62.8%, playability ~20.0%; fast MCTS rollout ~26.0%. | Investigate weak choices before optimizing their cost. |
| Schotten Totten | Heuristic evaluator ~84%; virtual claims ~31.5%; MCTS claim-completion checks ~28.2%. | Secondary target; preserve exact public-information claim semantics. |
| 4IR | AlphaBeta move ordering ~43.7%, heuristic ~36%; fast MCTS tactical rollout ~82.1%. | Lower urgency; heuristic is already ~0.29 ms and AlphaBeta has useful measured strength. |

## Recommended next work

1. Correct profiler seeding and effective-budget reporting; preserve these runs
   as the original baseline and start a new result directory after changes.
2. Fix and regression-test Kingdomino draft evaluation; rerun identical cases
   plus untouched holdout deals before any weight optimization.
3. Add a bounded Solitaire search diagnostic and capture the slow state. Complete
   the missing fast-MCTS scorecard separately if needed; do not rerun every game.
4. Investigate Odin losses; profile Checkers legal-action/terminal work on
   representative states. Make one small change at a time, with before/after
   checks under equal effective budgets.
5. Extend the promising baselines to varied deterministic openings and other
   supported player counts. No Elo reset or blanket retuning is warranted.

No gameplay implementation or stored result was changed during this review.
The diagnostic trace is saved locally as
`.codex_tmp/baseline-review-kingdomino-probe.json`. Input scorecards are under
`artifacts/baselines/20260929-01/`; profiler input is
`artifacts/profiles/all-games-20260929-01.json`. These generated inputs are
ignored files; this report retains the measurements and interpretation.
