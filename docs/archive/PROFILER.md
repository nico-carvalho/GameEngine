# Profiler Notes (Post-Fix Update — April 2026)

Systematic profiling of all agents × all games using `cProfile`.
All runs on Python 3.9 / Windows 10 / single core, seed=42.

---

## May 11, 2026 -- Step 11 search, GA, RL-prep, and artifact cleanup

Artifacts:

| Artifact | Scope |
|---|---|
| `artifacts/step11_odin_pruned_pairs_seed1101.json` | Odin pruned IS-PUCT validation |
| `artifacts/step11_kingdomino_profiles_seed1102.json` | Kingdomino larger d8/d30/IS-PUCT validation |
| `artifacts/step11_profile_odin_kingdomino_seed1103.json` | Odin/Kingdomino profiler after pruned IS-PUCT |
| `artifacts/step11_smoke_seed1999.json` | Final reduced all-game Step 11 smoke |
| `artifacts/search_data/4ir_ab_d4_seed1300.jsonl` | 4IR AlphaBeta depth-4 RL search data |

Findings:

| Area | Result |
|---|---|
| Odin pruned IS-PUCT | `odin_is_puct_pruned_fast` edged `is_puct_fast` 21-19 but stayed at 37.5% vs `heuristic_tuned`; keep experimental and out of UI. |
| Odin profiler | Rollout scoring remains the dominant cost path (`games.odin.rollout._play_score` and `games.odin.policy.structure_score_from_counts`). |
| Kingdomino profiles | d30 beat d8 45-15; `is_puct_strong` beat d30 46-14. This confirms the current speed/quality split. |
| Kingdomino profiler | Placement remains the hot path: `best_rollout_placement`, `_can_place_skeleton`, `_half_quality`, and `_placement_quality_skeleton`. |
| Kingdomino GA | Rejected: validation vs `mcts_trunc_8_fast` was 0-24. Restored `configs/kingdomino/heuristic/latest.json` to v2/default weights after the tuner saved rejected v3. |
| 4IR RL prep | Search-data generation produced 1,300 examples with 0 skips. Training is blocked until PyTorch is installed. |
| Final smoke | Passed with exit code 0. The one-off tiny-budget ST PIMC/MCTS warning artifact was moved out of the active artifact set during cleanup. |

Artifact cleanup:

- Current authoritative artifacts are listed in `artifacts/README.md`.
- Pre-Step-6 JSONs moved to `artifacts/archive/pre_step6/`.
- Temporary pytest/tmp folders moved to `artifacts/archive/tmp/`.

## May 11, 2026 -- Step 10 Kingdomino validation and cleanup

Artifact:

| Artifact | Scope |
|---|---|
| `artifacts/step10_kingdomino_pairs_seed1001.json` | 24-base paired Kingdomino block after Step 9 placement pruning |

Result:

| Pair | Result |
|---|---|
| `mcts_trunc_8_fast` vs `mcts_trunc_30_long` | d30 edged d8 26-22 at ~41.5 ms/move vs ~15.0 ms/move. |
| `mcts_trunc_30_long` vs `is_puct_strong` | `is_puct_strong` won 39-9 at ~149.9 ms/move vs ~43.1 ms/move. |

Decision: keep Kingdomino profiles separated by budget/quality. d8 remains the
fast profile, d30 remains the balanced long MCTS profile, and `is_puct_strong`
remains the expensive quality profile. No default/UI promotion change from this
block alone.

Cleanup from Steps 7-9:

- Odin shared policy/hand-structure helpers moved to `games.odin.policy`.
- Kingdomino removed the unused broad `_candidate_cells()` path after
  terrain-origin candidates became the placement hot path.
- Schotten Totten v6 weights are now direct `DEFAULT_WEIGHTS`, not a post-hoc
  update.

## May 11, 2026 -- Step 9 Odin/Kingdomino profile pass

Artifacts:

| Artifact | Scope |
|---|---|
| `artifacts/step9_odin_pairs_seed901.json` | Odin paired check before Step 9 code changes |
| `artifacts/step9_profile_odin_seed902.json` | Odin random-vs-model profile before Step 9 code changes |
| `artifacts/step9_profile_kingdomino_seed903.json` | Kingdomino random-vs-model profile before placement pruning |
| `artifacts/step9_st_pairs_seed904.json` | ST small paired stability check |
| `artifacts/step9_odin_pairs_post_seed921.json` | Odin paired check after prior/rollout-cost changes |
| `artifacts/step9_profile_kingdomino_post_cache_seed923.json` | Kingdomino profile after terrain-origin candidate pruning/cache |
| `artifacts/step9_kingdomino_pairs_post_seed924.json` | Kingdomino post-patch paired strength sanity check |

Findings:

| Game | Finding |
|---|---|
| Odin | Reweighted IS-PUCT priors narrowed the `heuristic_tuned` vs `is_puct_fast` gap from 25-15 to 23-17 in the paired blocks, but search still trails the tuned heuristic. Rollout scoring remains the hot path, so Odin search needs more policy/action-set work before promotion. |
| Kingdomino | Terrain-origin placement candidates produced the strongest Step 9 runtime win. In the random-vs-model profile shape, `is_puct_strong` moved from ~471 ms/move to ~333 ms/move, d30 from ~99 ms/move to ~70 ms/move, and d8 from ~36 ms/move to ~32 ms/move. |
| Schotten Totten | The promoted v6 heuristic still dominates the small search block, beating d8 22-2 and `is_puct_fast` 18-6. No new ST code change is indicated by this pass. |

Follow-up: the first post-patch Kingdomino paired block still favored d30 over
d8 13-11 and `is_puct_strong` over d30 20-4. Use a larger 20-40 base block
before changing default/UI recommendations. Keep Odin `heuristic_tuned` as the
practical profile until search closes the strength gap.

## May 11, 2026 -- Step 7 tuned-value search smoke

Implementation changes:

- Schotten Totten code `DEFAULT_WEIGHTS` now include the v6 GA candidate.
  Config-backed loading remains explicit through `heuristic_tuned`.
- Added explicit tuned-value search keys:
  `mcts_trunc_8_tuned`, `mcts_trunc_30_tuned`, `is_puct_tuned_fast`.
- `MCTSAgent` / `MCTSSearch` can accept an explicit rollout truncation
  `value_fn`; IS-PUCT uses `TunedLeafGuidance` for the same opt-in leaf
  evaluator shape.

Smoke artifacts:

| Artifact | Takeaway |
|---|---|
| `artifacts/step7_odin_tuned_search_smoke_seed701.json` | Tuned IS-PUCT beat fast IS-PUCT 9-3; tuned MCTS leaves did not improve d8/d30. |
| `artifacts/step7_st_promoted_tuned_smoke_seed702.json` | Promoted ST code defaults tied JSON tuned heuristic; tuned IS-PUCT beat fast IS-PUCT 8-4. |

Next profiler pass should compare tuned and untuned IS-PUCT on ST/Odin at
20-base paired games, then profile only if the strength signal survives.

Follow-up validation:

| Artifact | Takeaway |
|---|---|
| `artifacts/step8_odin_tuned_search_seed801.json` | Larger Odin block rejected tuned leaf search: plain `is_puct_fast` beat tuned 27-13, plain d8 beat tuned d8 30-10, and plain d30 beat tuned d30 27-13. |
| `artifacts/step8_st_tuned_search_seed802.json` | ST tuned d8 improved 26-14 but was slower; tuned IS-PUCT was only 21-19. Keep tuned search explicit/experimental. |

Code response: tuned search keys remain accepted by CLI, but are removed from
routine profiler/UI exposure. Odin rollout scoring now rewards hand-emptying,
uniform-hand preservation, lower sufficient plays, and cleaner PLAY-over-PASS
choices.

## May 11, 2026 -- Step 6 paired profile results

Artifacts:

| Artifact | Scope |
|---|---|
| `artifacts/step6_4ir_profiles_seed601.json` | 4IR reduced profile pairs, default profile, 20 base seeds |
| `artifacts/step6_st_profiles_seed602.json` | Schotten Totten reduced profile pairs, default profile, 20 base seeds |
| `artifacts/step6_kingdomino_profiles_seed603.json` | Kingdomino reduced profile pairs, default profile, 20 base seeds |
| `artifacts/step6_odin_profiles_seed604.json` | Odin reduced profile pairs, default profile, 20 base seeds |

Key results:

| Game | Result |
|---|---|
| 4 in a Row | `heuristic_tuned` tied code heuristic, lost 0-40 to AlphaBeta, lost 5-32-3 to `is_puct_fast`, and was only near-even vs `mcts_trunc_8_fast`. Do not promote tuned 4IR weights. |
| Schotten Totten | `heuristic_tuned` beat AlphaBeta 29-11, `mcts_trunc_8_fast` 37-3, and `is_puct_fast` 32-8. `is_puct_strong` only led 21-19 while costing ~95 ms/move vs ~2 ms/move. |
| Kingdomino | tuned heuristic equals code default. `mcts_trunc_30_long` beat d8 25-15 at ~47 ms/move; `is_puct_strong` beat d8 34-6 at ~153 ms/move. d16 was slower than d30 in this profile block. |
| Odin | `heuristic_tuned` beat code heuristic 35-5, d8 38-2, and `is_puct_fast` 29-11. d30 beat d8 30-10, but search still trails the tuned greedy policy. |

Profiler implication: Step 7 should improve search/value integration and
per-game profile selection rather than adding more broad model keys.

## May 11, 2026 -- Step 5 GA results and Step 6 profile prep

The Schotten Totten turn-cap issue in GA was corrected before rerunning the
full small GA. The latest ST run completed without the repeated
`max_turns=10000` warning pattern and saved `configs/schotten_totten/heuristic/latest.json`
v6 with fitness `0.8125` vs `heuristic_tuned`.

Step 5 candidate-config read:

| Game | Latest tuned config | Profiler/benchmark stance |
|---|---|---|
| 4 in a Row | v4, fitness `0.7500` vs `mcts_trunc_8_fast`; `empty_center=0`, `opp_count=0`. | Validate against AlphaBeta and `is_puct_fast`; do not promote from this small run alone. |
| Odin | v4, fitness `0.6875` vs `heuristic_tuned`; `high_cards=0`, `score_advantage=0`. | Good candidate for profile validation; keep zero-weight feature gates. |
| Kingdomino | v2, fitness `0.1875` vs `mcts_trunc_8_fast`; unchanged defaults. | Treat as failed/no-gradient run; do not promote. |
| Schotten Totten | v6, fitness `0.8125` vs `heuristic_tuned`; `winning_paths=0`. | Strong candidate, but validate against search profiles before code-default promotion. |

Step 6 should benchmark a reduced model set per game instead of running every
legacy alias. Use explicit model keys in new artifacts and keep aliases only
for compatibility.

## May 10, 2026 -- Search profile naming and rollout smoke

This pass did not promote new defaults. It made profiles easier to compare
and added two rollout policies that need paired follow-up:

- New explicit benchmark keys: `mcts_full`, `mcts_trunc_8_fast`,
  `mcts_trunc_16_strong`, `mcts_trunc_30_long`, `is_puct_fast`,
  `is_puct_strong`; legacy keys remain available.
- `heuristic_tuned` is the only config-backed heuristic agent. Plain
  `heuristic` and `game.heuristic()` use code defaults.
- MCTS now exits through `forced_action()` at the root for obvious legal
  tactics; 4 in a Row is the first beneficiary.
- 4 in a Row and Odin now have game-specific rollout policies.

Smoke checks with the bundled Python runtime:

| Scope | Result |
|---|---|
| `py_compile` touched Python files | Passed. |
| Targeted Python tests | 15 passed. |
| Broader search/no-cheating/observability tests | 180 passed, 5 skipped. |
| Full Python suite | 500 passed, 7 skipped. |
| JS renderer suite | 29 passed via `npm.cmd test`. |
| 4IR tiny matrix for `mcts_full`, `mcts_trunc_8_fast`, `is_puct_fast`, `heuristic_tuned` | Passed. |
| KD/ST tiny matrix for `mcts_full`, `mcts_trunc_8_fast`, `is_puct_fast` | Passed. |
| Odin tiny matrix for `mcts_trunc_8_fast`, `is_puct_fast` | Passed at `max_turns=2000`; `max_turns=200` was too low and hit the existing turn cap. |

Artifacts from this pass:

| Artifact | Scope | Takeaway |
|---|---|---|
| `artifacts/smoke_all_profiles_tiny_seed42.json` | All games, explicit profiles, tiny profile | All new keys instantiate and play. Strong keys intentionally ignore tiny budget and are expensive. |
| `artifacts/smoke_all_core_default_2_seed52.json` | All games, 2 default games per model | `mcts_trunc_8_fast` is the cheapest practical MCTS profile across games; full MCTS remains expensive on Odin. |
| `artifacts/smoke_aliases_tiny_seed53.json` | Legacy aliases | Existing keys still work. |
| `artifacts/profile_core_explicit_default_seed62.json` | All games, explicit core profiles | 4IR is dominated by `_has_win_at`/`drop_row`; ST by rollout/claim proof; KD by placement skeleton scans; Odin by rollout policy grouping. |
| `artifacts/profile_odin_rollout_list_counts_seed64.json` | Odin after replacing rollout `Counter`/dict counts with fixed lists | `mcts_trunc_8_fast` stayed in the tens of ms/move; grouping cost is lower but rollout scoring still dominates. |
| `artifacts/paired_4ir_profiles_default_10_seed72.json` | 4IR paired, 10 base seeds | d8 trunc beat full MCTS 12-6-2, roughly tied d30, lost to IS-PUCT fast and AlphaBeta. |
| `artifacts/paired_odin_profiles_default_5_seed73.json` | Odin paired, 5 base seeds | Full MCTS and IS-PUCT beat d8; d8 tied d30 at much lower latency; tuned heuristic beat code-default heuristic 9-1. |
| `artifacts/paired_kd_st_profiles_default_5_seed74.json` | KD/ST paired, 5 base seeds | KD full/d30/IS-PUCT slightly beat d8 at higher cost; ST d8 beat full and d30 but lost to IS-PUCT. |

Next profiler work: do not run GA broadly yet. First optimize 4IR tactical
win checks if MCTS/IS-PUCT speed matters, and simplify/ablate Odin rollout
scoring because full MCTS is still far too slow operationally.

## May 4, 2026 -- GA tuner reliability pass

The heuristic GA runner is now a more reliable benchmark harness rather
than a weak-opponent win-rate loop.

What changed:

- `cli.tune_heuristic` now evaluates through `experiments.match_runner.run_match`,
  so imperfect-information games use the same no-leak PIMC wrapper as fair
  benchmarks and tournaments.
- `--seat-swap` splits the requested game budget across candidate seat 0
  and candidate seat 1. This removes a major first-player bias from small
  samples without doubling `--games-per-eval`.
- Opponents now include benchmark search keys (`mcts_trunc_8`,
  `is_puct_pg`, `is_puct_pg_strong`, etc.), which is the right response to
  the observed `1.0` fitness saturation vs weak heuristic opponents.
- `--validation-games` runs a holdout block after GA selection. Use it to
  catch overfit configs before promoting `configs/*/heuristic/latest.json`.
- Aborted matches are scored as `0.0` by default; `--strict-matches` restores
  exception-raising for debugging. A tiny ST smoke still hit a heuristic-vs-
  heuristic turn cap under PIMC, so that reliability issue remains worth
  profiling separately.

Smoke verification:

| Scope | Command shape | Result |
|---|---|---|
| 4IR | 1 generation, seat-swap, `alphabeta`, validate vs `is_puct_pg` | Passed. |
| ST | 1 generation, 2 total games, seat-swap, PIMC K=1, validate vs `is_puct_pg` | Passed with validation breakdown reporting wins/losses/aborts. |
| Kingdomino | 1 generation, seat-swap, `mcts_trunc_8`, validate vs `is_puct_pg_strong` | Passed. |
| Odin | 1 generation, seat-swap, PIMC K=1, validate vs `is_puct_pg` | Passed. |

Parallel verification note: `--workers 2` could not be exercised in this
sandbox because Windows multiprocessing pipe creation was denied before
the tuner logic ran. The worker function now calls the same top-level
`_evaluate_config` path as sequential mode.

---

## May 4, 2026 -- ST claim cleanup and Kingdomino playable candidates

New artifacts:

| Artifact | Scope | Result |
|---|---|---|
| `artifacts/profile_st_first_claimable_seed1810.json` | ST `is_puct_pg` and `mcts_trunc_16` after direct first-claim rollout handling | `is_puct_pg` stayed around 83.5 ms/move on this seed; `mcts_trunc_16` around 19.7 ms/move. Claim proof is still a main ST bottleneck, but rollout no longer allocates the full claim list just to pick the first claim. |
| `artifacts/paired_st_first_claimable_default_10_seed1812.json` | ST paired sanity check after claim cleanup | `is_puct_pg` beat AlphaBeta 12-8 and `mcts_trunc_16` 18-2. Direction matches the previous 20-base block. |
| `artifacts/paired_kingdomino_mcts_trunc_8_150_seed1811.json` | Kingdomino named 150-iteration d8 truncation check | `mcts_trunc_8_150` did not beat `is_puct_pg_strong` in this 5-base block and only tied default `mcts_trunc_8` while costing more. Keep it experimental. |

Implementation notes:

- Added `SchottenTottenState.first_claimable_frontier()` for rollout claim
  phases. It preserves the exact public claim proof but returns one legal
  claim without allocating every claim action.
- Replaced ST mask card counts with a Python-version-compatible popcount
  helper.
- Added web UI agent entries for the game-specific candidates currently worth
  testing against: `ST IS-PUCT-PG`, `Kingdomino MCTS-Trunc-8`, and
  `Kingdomino IS-PUCT Strong`.
- Added benchmark model key `mcts_trunc_8_150` so fixed 150-iteration d8 MCTS
  can be compared directly without using the whole `strong` profile.

Current profiler decision:

1. ST `is_puct_pg` is the stronger search candidate, but claim proof and
   rollout still dominate enough that AlphaBeta remains the cheap baseline.
2. Kingdomino `mcts_trunc_8_150` is not a promotion candidate from this run.
   It exists as an experiment key; default `mcts_trunc_8` is still the cheaper
   practical MCTS option, while `is_puct_pg_strong` remains the strength option.

---

## 1. Issue Tracker — Status of All Identified Anomalies

### FIXED

| ID | Component | Description | What was done |
|---|---|---|---|
| MCTS-1 | All games | `deepcopy` in `clone_state` — 20–53 % of MCTS time | Hand-written `copy()` for all 3 game states. `clone_state` is no longer in the top-20 hotspots for any MCTS run. |
| MCTS-3 | Kingdomino | `valid_placements` / `_candidate_cells` recomputed per call, no cache | Added `_candidates_cache` dirty-flag on `Board`; invalidated on `place_tile` / `remove_positions`. Helps HeuristicAgent and AlphaBeta (same board queried multiple times). Does **not** help MCTS rollout (board changes every step). |
| ST-H-1 / AB-2 | Schotten Totten | `_opponent_cannot_win` uncached in heuristic | Created `_opponent_cannot_win_fast` in `evaluation.py` with early-exit bounds check. Cuts short when the best-possible combination using the highest unrevealed cards cannot beat the player. |
| AB-6 / KD-H-1 | Kingdomino | `find_domains` BFS on every heuristic call, no cache | Added `_domains_cache` dirty-flag on `Board`. Same board is now evaluated in O(1) for repeated calls. Helps HeuristicAgent and AlphaBeta. |
| OD-H-1 | Odin | `valid_plays` called twice per candidate (enum + score) | `_count_valid_plays` wrapped with `@lru_cache` keyed on `(tuple(hand), table_count, table_value)`. Deduplicates the scoring call. |
| OD-H-2 | Odin | Fresh `Counter` objects in `_hand_uniformity_score` | Replaced with inline dict counting. Eliminates repeated object creation. |

### FIXED — Session 5 (April 30, 2026) — Exact chance sampler, belief collapse, fair search benchmark

Context: Schotten Totten already reduced chance branching in AlphaBeta and
MCTS tree expansion through `chance_outcomes_bucketed`, but rollout and
environment chance resolution still materialized raw chance outcome lists for
single draws. Also, `BeliefAlphaBetaAgent` repeated the same exact state K
times on perfect-information games such as 4 in a Row.

| ID | Component | Description | What was done |
|---|---|---|---|
| CHANCE-SAMPLE-1 | All stochastic games | Hot paths sampled chance by materializing `chance_outcomes` even when only one exact draw was needed | Added `Game.sample_chance_action(state, rng)` with a safe inverse-CDF default. MCTS rollout, IS-PUCT, `Environment`, the web `GameSession`, and ST profiling now call this hook. The contract is exact: it must match `chance_outcomes`; lossy reduction remains in `chance_outcomes_bucketed`. |
| MCTS-ST-CHANCE | Schotten Totten | Rollout after every PLAY built a list of every remaining `("DRAW", card)` outcome | `SchottenTottenGame.sample_chance_action` now samples `rng.choice(state.deck.cards)` and returns `("DRAW", card)`. This preserves the full card/color distribution and avoids rollout-time chance-list allocation. |
| BELIEF-4IR | Perfect-information games | `BeliefAlphaBetaAgent(num_worlds=K)` searched the same exact state K times because the default belief model clones the state | BeliefAlphaBeta now uses one effective world whenever `GameType.IMPERFECT_INFORMATION` is absent, and reports `effective_num_worlds` / `samples_used` in `SearchResult`. 4 in a Row no longer pays an 8x redundant-search tax. |
| BENCH-FAIR-SEARCH | Search baselines | Older `benchmark_agents` measured direct agents and could bypass the no-hidden-info wrapper used by tournaments/UI | Added `cli.fair_benchmark_search`, which compares `mcts` vs `is_puct` and `alphabeta` vs `belief_alphabeta` through `experiments.match_runner.run_match`. It reports win/draw/loss, average reward, average decision time, and p95 latency under the same PIMC/no-leak path as tournaments. |

#### Smoke timings (small budgets, seed=42)

| Benchmark | Config | Result |
|---|---|---|
| Schotten Totten MCTS vs IS-PUCT | 1 game, 20 iterations, `pimc_worlds=1` | MCTS avg 95.0 ms / p95 323.6 ms; IS-PUCT avg 85.5 ms / p95 237.7 ms; draw in this sample |
| Schotten Totten AlphaBeta vs BeliefAlphaBeta | 1 game, depth 1, K=1 | AlphaBeta avg 9.2 ms; BeliefAlphaBeta avg 9.8 ms; draw in this sample |
| 4 in a Row AlphaBeta vs BeliefAlphaBeta | 1 game, depth 2, requested K=8 | AlphaBeta avg 11.3 ms; BeliefAlphaBeta avg 13.4 ms after collapsing to one effective world |

### FULL-GAME CPROFILE MATRIX — Session 6 (April 30, 2026)

Context: the previous Random-vs-agent matrix measured latency and rewards, but
did not show call-stack hotspots. Added `cli.profile_search_agents`, which runs
one full `Random` vs model match per registered game/model through
`experiments.match_runner.run_match`, captures `cProfile`, and writes structured
top cumulative/self-time rows. Latest run:

```powershell
python -m cli.profile_search_agents --top 30 --display-top 8 --seed 42 `
  --output-json artifacts/search_profile_matrix_seed42.json
```

#### End-to-end profile time

| Game | Heuristic | MCTS | IS-PUCT | AlphaBeta | BeliefAB |
|---|---:|---:|---:|---:|---:|
| 4 in a Row | 0.025s | 0.651s | 0.552s | 3.164s | 2.716s |
| Schotten Totten | 0.276s | **97.067s** | **50.682s** | 2.424s | 20.809s |
| Kingdomino | 0.033s | 15.714s | 8.035s | 0.862s | 0.490s |
| Odin | 0.046s | 14.540s | 3.041s | 0.134s | 1.415s |

#### Dominant self-time hotspots

| Game/model | Top hotspot evidence | Interpretation |
|---|---|---|
| ST MCTS | `sorted` 15.2s, `heuristic_rollout_policy` 13.4s, `_opponent_cannot_win` 13.2s, `public_unrevealed_pool` 10.1s, `combination_power` 9.3s | The current bottleneck is rollout/claim evaluation, not chance-list sampling. MCTS spends most time repeatedly deciding whether claims are possible and ranking frontier/card combinations. |
| ST IS-PUCT | `_opponent_cannot_win` 11.5s, `sorted` 10.0s, `combination_power` 6.2s, rollout policy 3.5s | IS-PUCT is about 2x faster than UCT here, but it hits the same Schotten rollout/claim pipeline. |
| ST AlphaBeta / BeliefAB | `_hand_quality` 0.54s / 4.65s, `public_unrevealed_pool` 0.24s / 2.0s, `sorted` 0.26s / 2.2s | AlphaBeta is already practical at depth 2; BeliefAB scales mostly linearly with K and spends time in heuristic leaf evaluation. |
| Kingdomino MCTS / IS-PUCT | `_can_place_fast` 5.25s / 2.51s, `_candidate_cells` 1.14s / 0.52s, `valid_placements` 0.91s / 0.43s | Spatial placement scanning dominates. This is game-inherent, but rollout candidate reduction or cached neighbor masks could help. |
| Odin MCTS | `rollout` self 1.48s, `_valid_plays_cached` 1.24s, `Random.getstate` 0.88s, `_apply_play` 0.62s | Odin is acceptable; remaining cost is spread across rollout, valid-play generation, and deterministic undo snapshots. |
| 4 in a Row IS-PUCT | `_make_hashable` 0.118s and `information_state_key` cumulative 0.218s | Generic observation hashing is visible even in perfect-info games. A compact per-game `information_state_key` would remove this overhead. |
| 4 in a Row AlphaBeta | `_raw_score` 0.53s, `drop_row` 0.33s, `_has_win_at` 0.23s | Depth-5 AlphaBeta is evaluation-heavy; still small enough for this game, but slower than MCTS/IS-PUCT at tournament settings. |

#### Revised recommendation from profiler evidence

1. **Keep all current agent families**, but keep the stability labels:
   `random`, `heuristic`, `alphabeta`, and `mcts` are stable baselines;
   `belief_alphabeta` and `is_puct` remain experimental but important;
   4-in-a-row RL and Schotten MLP remain concrete model baselines, not a
   generic model system.
2. **Do not train RL hard yet.** The strongest teachers are still moving.
   ST MCTS/IS-PUCT are dominated by rollout/claim costs, and BeliefAB is
   expensive at K=8. Training now would learn from unstable or impractical
   teachers.
3. **Promote AlphaBeta as the practical ST baseline for now.** ST AlphaBeta
   full-game profile was 2.4s, while ST MCTS was 97s and ST IS-PUCT was 51s.
   Use AlphaBeta/BeliefAB for search-data experiments until MCTS is fixed.
4. **Change the next ST MCTS work from “chance progressive widening first” to
   “rollout/claim pipeline first.”** The profiler shows the highest ROI is:
   cache or precompute public unrevealed pools per rollout/evaluation state;
   add a cheaper claimability approximation for rollout policy; reduce repeated
   `sorted`/`combination_power` work; and test heuristic rollout truncation for
   ST. Progressive widening remains useful later, but it is not the top hotspot.
5. **Improve IS-PUCT priors after rollout cost is reduced.** IS-PUCT is faster
   than UCT across all games, but on ST it still pays the same expensive rollout
   pipeline. Better priors alone will not fix the 50s profile unless rollout
   depth/cost drops.
6. **Add compact information-state keys for perfect-info games.** 4 in a Row
   IS-PUCT spends visible time in generic `_make_hashable`; using a direct board
   tuple key would be a small generic-quality improvement.
7. **Kingdomino MCTS optimization is second priority.** `_can_place_fast` and
   `_candidate_cells` dominate; consider rollout candidate limiting or neighbor
   mask precomputation only after ST is under control.

### IMPLEMENTED — Session 7 (April 30, 2026) — Matrix benchmarks, search stats, and ST MCTS speed pass

Implemented the next recommendation chunk:

- `cli.fair_benchmark_search --matrix` now runs `Random` vs
  `heuristic`, `alphabeta`, `belief_alphabeta`, `mcts`, and `is_puct`
  across registered games and tiny/default/strong budget profiles.
  The optional `mcts_trunc` model key enables heuristic-truncated rollout
  experiments, and `mcts_pw` enables exact-chance progressive widening
  experiments while leaving stable `mcts` unchanged.
- `MCTSAgent` and `InformationSetPUCTAgent` now expose profile stats:
  rollout average/max depth, chance samples, tree node count,
  root legal coverage, terminal rollout rate, truncation rate, and
  safety-cap rollouts.
- MCTS now has optional progressive widening for high-fanout action and
  chance nodes. The stable UCT baseline keeps existing behavior unless
  `progressive_widening=True` is requested.
- Schotten Totten policy priors were strengthened with public-only
  signals: claim urgency, threat blocking, frontier completion pressure,
  hand flexibility, and visible formation pressure.
- Schotten Totten rollout/claim hot path was optimized with cached
  public unrevealed pools, cached public completion checks, and top-k
  rollout action selection without sorting the entire move list.

#### New benchmark/profiler commands

```powershell
python -m cli.fair_benchmark_search --matrix --matrix-games all `
  --profiles tiny default --models heuristic alphabeta belief_alphabeta mcts mcts_trunc is_puct `
  --seed 42 --output-json artifacts/fair_matrix.json

python -m cli.fair_benchmark_search --matrix --matrix-games schotten_totten `
  --profiles tiny default --models heuristic alphabeta belief_alphabeta mcts is_puct mcts_pw `
  --seed 21 --output-json artifacts/fair_matrix_st_search_seed21.json

python -m cli.profile_search_agents --games schotten_totten --models mcts is_puct `
  --top 20 --display-top 6 --seed 42 `
  --output-json artifacts/search_profile_st_mcts_after_seed42.json
```

#### Schotten Totten cProfile after the speed pass

Same profiler shape as session 6, Schotten Totten only:

| Agent | Before session 7 | After session 7 | Change |
|---|---:|---:|---:|
| MCTS | 97.067s | 57.886s | ~40% faster |
| IS-PUCT | 50.682s | 24.409s | ~52% faster |

Top remaining self-time hotspots after the pass:

| Agent | Remaining hotspots | Interpretation |
|---|---|---|
| ST MCTS | `heuristic_rollout_policy` 12.2s, `public_unrevealed_pool` 6.4s, `sorted` 5.7s, `legal_moves` 3.2s, `_opponent_cannot_win` 2.1s | The optimization worked, but the rollout policy is still the dominant path. The next gains should come from avoiding full `legal_moves()` during rollout fallback and making claim approximation cheaper when exact legality is not immediately needed. |
| ST IS-PUCT | `heuristic_rollout_policy` 3.9s, `sorted` 2.3s, `public_unrevealed_pool` 2.1s, `combination_power` 1.4s, `_completion_can_beat` 1.2s | IS-PUCT now benefits strongly from the same rollout/claim improvements. Priors are better, but rollout cost still dominates more than tree policy. |

Small Schotten matrix (`seed=21`, one game/profile) showed:

| Profile | Agent | Reward vs Random | Avg decision |
|---|---|---:|---:|
| tiny | MCTS | 0.500 | 20.9ms |
| tiny | IS-PUCT | 0.500 | 20.7ms |
| tiny | MCTS-PW | 0.500 | 19.0ms |
| default | MCTS | 1.000 | 196.6ms |
| default | IS-PUCT | 1.000 | 254.8ms |
| default | MCTS-PW | 0.500 | 178.0ms |

All-game tiny/default matrix (`seed=42`, one game/profile, no `mcts_pw`)
was written to `artifacts/fair_matrix_all_tiny_default_seed42.json`.
It validated that every current registered game can run the five main
search families through the same no-leak matchup path. Because this is
only one game per cell, use it for plumbing/speed smoke only, not final
strength claims. Notable timing shape:

| Game/profile | Fast practical agents | Slow agents to watch |
|---|---|---|
| 4 in a Row default | heuristic 2.6ms, MCTS 9.3ms | AlphaBeta/BeliefAB ~190ms at current depth |
| Schotten default | AlphaBeta 58.2ms, Heuristic 9.8ms | MCTS 253.0ms, IS-PUCT 312.3ms |
| Kingdomino default | AlphaBeta 26.0ms, BeliefAB 16.8ms | MCTS 76.1ms, IS-PUCT 92.4ms |
| Odin default | AlphaBeta 2.7ms, BeliefAB 5.8ms | MCTS/IS-PUCT ~18-23ms |

Updated recommendation:

1. Keep the classification unchanged: stable baselines are `random`,
   `heuristic`, `alphabeta`, `mcts`; experimental but important agents
   are `belief_alphabeta` and `is_puct`; concrete model baselines stay
   4-in-a-row RL and Schotten search-policy MLP.
2. Do not train RL hard yet. The search teachers are now more observable,
   but ST MCTS/PUCT still have rollout-cost and variant-quality questions.
3. Keep AlphaBeta as the practical Schotten baseline for data generation
   today. MCTS is much faster than before, but still tens of seconds in a
   full cProfile game at tournament settings.
4. Next ST speed target: remove the rollout fallback to full
   `legal_moves()` where possible, then add a cheap claimability
   approximation for rollout ranking. Exact claim legality must still be
   used before returning a `CLAIM`.
5. Keep `mcts_pw` experimental. It is faster in the tiny/default
   Schotten sample, but weaker in the one-game default sample. It needs a
   larger fair matrix before promotion.
6. After ST rollout cost drops again, benchmark stronger IS-PUCT priors
   over more games; priors now use the right signals, but one-game samples
   are not enough for strength claims.

### BENCHMARK/PROFILE RUN - Session 8 (May 1, 2026) - Default profile matrix and cProfile targets

Goal: run enough games to choose the next optimization target, then inspect
real cProfile hot paths rather than relying on aggregate win-rate or latency
statistics alone.

#### Commands and artifacts

```powershell
python -m cli.fair_benchmark_search --matrix --matrix-games all `
  --profiles default --matrix-games-per-cell 5 `
  --models heuristic alphabeta belief_alphabeta mcts mcts_trunc is_puct mcts_pw `
  --max-turns 10000 --seed 101 `
  --output-json artifacts\fair_matrix_all_default_5games_seed101.json

python -m cli.profile_search_agents --profile default `
  --games schotten_totten kingdomino four_in_a_row `
  --models mcts mcts_trunc is_puct mcts_pw alphabeta belief_alphabeta `
  --top 20 --display-top 5 --seed 202 `
  --output-json artifacts\profile_selected_default_seed202.json

python -m cli.fair_benchmark_search --matrix --matrix-games schotten_totten `
  --profiles default --matrix-games-per-cell 10 `
  --models heuristic alphabeta belief_alphabeta mcts mcts_trunc is_puct mcts_pw `
  --max-turns 10000 --seed 303 `
  --output-json artifacts\fair_matrix_schotten_default_10games_seed303.json
```

The 5-game all-game default matrix took about 185s. The selected cProfile
matrix took about 69s. The focused 10-game Schotten Totten matrix took about
212s.

#### Schotten Totten default matrix, 10 games

| Agent | Reward vs Random | Avg decision | p95 decision | W/L/D |
|---|---:|---:|---:|---:|
| heuristic | 0.850 | 6.3ms | 8.5ms | 7/0/3 |
| alphabeta | 0.550 | 51.6ms | 91.1ms | 2/0/8 |
| belief_alphabeta | 0.750 | 101.9ms | 157.9ms | 5/0/5 |
| mcts | 0.900 | 186.0ms | 465.3ms | 9/1/0 |
| mcts_trunc | 0.950 | 52.8ms | 79.7ms | 9/0/1 |
| is_puct | 0.950 | 227.8ms | 520.9ms | 9/0/1 |
| mcts_pw | 0.900 | 166.4ms | 417.1ms | 8/0/2 |

Interpretation: `mcts_trunc` is the most important current Schotten Totten
candidate. In this sample it matched IS-PUCT reward while using roughly the
same decision time as AlphaBeta and about one quarter of IS-PUCT latency.
Do not promote it as the stable default from one 10-game sample, but tune it
before spending more time on new neural models.

#### All-game default matrix, 5 games per cell

| Game | Main finding |
|---|---|
| 4 in a Row | AlphaBeta and BeliefAB are much slower than MCTS at current depths. This is not the first optimization target because the game already has fast heuristic/MCTS/RL baselines. |
| Schotten Totten | Search cost is still the pain point. `mcts_trunc` was both strong and much faster than full MCTS/IS-PUCT in the default profile. |
| Kingdomino | MCTS and IS-PUCT are workable but placement generation dominates cProfile. Optimize after Schotten Totten. |
| Odin | All search families are fast enough at default profile. No immediate profiler work needed. |

Selected all-game timings:

| Game | Agent | Reward vs Random | Avg decision | p95 decision |
|---|---|---:|---:|---:|
| four_in_a_row | alphabeta | 1.000 | 158.9ms | 289.7ms |
| four_in_a_row | mcts | 0.800 | 6.3ms | 8.9ms |
| schotten_totten | mcts | 0.700 | 145.5ms | 348.7ms |
| schotten_totten | mcts_trunc | 1.000 | 46.6ms | 68.8ms |
| schotten_totten | is_puct | 0.900 | 209.5ms | 428.8ms |
| kingdomino | mcts | 0.909 | 69.6ms | 174.9ms |
| kingdomino | is_puct | 1.000 | 100.4ms | 220.2ms |
| odin | mcts_trunc | 1.000 | 15.3ms | 27.6ms |

#### cProfile hotspots at default profile

| Game/agent | Profile time | Avg decision | Top self-time functions |
|---|---:|---:|---|
| ST MCTS | 12.714s | 423.4ms | `heuristic_rollout_policy` 2.41s, `sorted` 1.51s, `combination_power` 1.24s, `_completion_can_beat` 0.86s, `public_unrevealed_pool` 0.85s |
| ST MCTS-Trunc | 3.084s | 109.8ms | `heuristic_rollout_policy` 0.57s, `sorted` 0.33s, `public_unrevealed_pool` 0.19s, `_hand_quality` 0.13s |
| ST IS-PUCT | 13.982s | 481.7ms | `heuristic_rollout_policy` 2.44s, `sorted` 1.41s, `public_unrevealed_pool` 1.03s, `combination_power` 0.72s, `_completion_can_beat` 0.60s |
| ST MCTS-PW | 10.371s | 370.0ms | `heuristic_rollout_policy` 2.06s, `sorted` 1.11s, `public_unrevealed_pool` 0.81s |
| ST AlphaBeta | 2.518s | 92.8ms | `_hand_quality` 0.55s, `sorted` 0.27s, `public_unrevealed_pool` 0.25s |
| ST BeliefAB | 5.076s | 187.6ms | `_hand_quality` 1.12s, `sorted` 0.53s, `public_unrevealed_pool` 0.50s |
| Kingdomino MCTS | 3.295s | 136.9ms | `_can_place_fast` 1.17s, `_candidate_cells` 0.24s, `dict.get` 0.24s, `valid_placements` 0.20s |
| Kingdomino IS-PUCT | 3.715s | 154.2ms | `_can_place_fast` 1.14s, `dict.get` 0.24s, `_candidate_cells` 0.24s |
| 4IR AlphaBeta | 3.044s | 380.4ms | `_raw_score` 0.52s, `drop_row` 0.33s, `any` 0.25s, `_has_win_at` 0.24s |
| 4IR BeliefAB | 3.199s | 533.1ms | Same shape as AlphaBeta: scoring plus repeated drop/win checks. |

#### Updated recommendation

1. Optimize Schotten Totten rollout/claim scoring first. Every expensive
   ST tree-search variant still spends most time in `heuristic_rollout_policy`,
   `sorted`, exact formation scoring, completion checks, and public pool access.
2. Tune and benchmark `mcts_trunc` before adding new models. The speed/strength
   tradeoff is currently much better than full MCTS and IS-PUCT in small samples.
   Run truncation-depth sweeps before promoting a default.
3. Keep `mcts_pw` experimental. It can reduce some broad expansion cost, but the
   profile still points at rollout scoring, not tree bookkeeping, as the main
   ST bottleneck.
4. After ST, optimize Kingdomino placement generation. `_can_place_fast` and
   `_candidate_cells` dominate MCTS/PUCT profiles.
5. Do not prioritize 4 in a Row AlphaBeta speed yet. MCTS and heuristic/RL
   paths are already fast enough for the current engine baseline.
6. The focused Schotten run emitted one warning from a wrapped Random/PIMC agent
   returning `None` after results had been written. Treat it as a follow-up
   robustness check if it repeats in future long benchmark runs.


### IMPLEMENTED - Session 9 (May 1, 2026) - ST rollout scoring cache and truncation sweep

Goal: optimize the Schotten Totten rollout/claim hot path without changing
claim legality or adding hidden-information channels. Every change in this
session keeps exact `CLAIM` validation public-only; the speed work is limited
to key construction and cached evaluation of already-public side/card tuples.

#### Code changes

- Added `append_card_tuple_to_key` for the 0/1/2-card side-key hot path.
  This preserves the same canonical ordering as `sorted`, but avoids list
  creation and generic sorting for hypothetical PLAY scoring.
- Added cached `_card_synergy_after_add(old_key, card_key)` and reused it in
  Schotten rollout scoring, PUCT policy priors, and `_hand_quality`.
- Added `SchottenTottenState.public_unrevealed_key(viewer_pid)` so exact
  claim proofs can use public `(value, color)` keys without constructing a
  fresh `ClanCard` pool first.
- Added benchmark model keys `mcts_trunc_8`, `mcts_trunc_16`, and
  `mcts_trunc_24`; existing `mcts_trunc` remains depth 12.

#### Commands and artifacts

```powershell
python -m cli.profile_search_agents --profile default `
  --games schotten_totten `
  --models mcts mcts_trunc is_puct mcts_pw alphabeta belief_alphabeta `
  --top 20 --display-top 5 --seed 607 `
  --output-json artifacts\profile_st_default_fastkeys_seed607.json

python -m cli.profile_search_agents --profile default `
  --games schotten_totten `
  --models mcts mcts_trunc is_puct alphabeta belief_alphabeta `
  --top 20 --display-top 5 --seed 608 `
  --output-json artifacts\profile_st_default_synergycache_seed608.json

python -m cli.fair_benchmark_search --matrix --matrix-games schotten_totten `
  --profiles default --matrix-games-per-cell 5 `
  --models mcts mcts_trunc_8 mcts_trunc mcts_trunc_16 mcts_trunc_24 is_puct `
  --max-turns 10000 --seed 710 `
  --output-json artifacts\fair_matrix_st_trunc_sweep_seed710.json
```

#### cProfile checkpoints

| Agent | Session 8 profile | Fast-key pass | Synergy-cache pass |
|---|---:|---:|---:|
| ST MCTS | 12.714s | 8.126s | 6.799s |
| ST MCTS-Trunc d=12 | 3.084s | 2.170s | 2.068s |
| ST IS-PUCT | 13.982s | 9.894s | 10.981s |
| ST AlphaBeta | 2.518s | 2.030s | 1.883s |
| ST BeliefAB | 5.076s | 4.055s | 3.457s |

These are not same-seed identical games, so treat them as profiling guidance,
not precise speedup proof. The shape is still clear: cached synergy and public
keys reduce the same hot paths identified in Session 8. IS-PUCT remains noisy
because the sampled game length and rollout count vary more.

#### Schotten truncation sweep, default profile, 5 games

| Agent | Reward vs Random | Avg decision | p95 decision |
|---|---:|---:|---:|
| mcts | 0.600 | 150.9ms | 406.6ms |
| mcts_trunc_8 | 0.800 | 31.7ms | 47.4ms |
| mcts_trunc | 0.700 | 44.0ms | 74.6ms |
| mcts_trunc_16 | 0.800 | 58.8ms | 110.4ms |
| mcts_trunc_24 | 0.800 | 86.7ms | 193.7ms |
| is_puct | 0.900 | 231.4ms | 545.9ms |

Recommendation after this pass:

1. Keep full `mcts` as the stable UCT baseline, but use `mcts_trunc_8/12/16/24`
   sweeps when optimizing Schotten Totten. Depth 8 is currently the best
   speed candidate; IS-PUCT is still the stronger but slower comparison point.
2. Do not promote a truncated depth from this 5-game sample. Run at least
   20 Schotten games per cell before changing tournament defaults.
3. The next ST speed target is exact claim proof: `_completion_can_beat`,
   `combination_power`, and `public_unrevealed_key` now dominate after rollout
   scoring cache hits. Any change there must preserve exact public claim
   legality; approximate claim checks are acceptable only for ranking, never
   for returning `CLAIM`.

### IMPLEMENTED - Session 10 (May 1, 2026) - Exact ST claim-proof index

Goal: keep Schotten Totten `CLAIM` legality exact while removing broad
completion enumeration from the hot path.

#### Code changes

- Increased `combination_power` cache capacity from 2,048 to 65,536, enough
  to cover all 24,804 possible 3-card clan combinations plus test/synthetic
  cases.
- Added a lazy exact completion-candidate index keyed by the opponent's
  visible partial side. Each candidate stores `(rank, sum, missing_mask)` and
  is sorted best-first, so proof stops as soon as remaining candidates cannot
  beat the claimed side.
- Added per-state public unseen-card masks. Legal claim proof now uses
  `public_unrevealed_mask(viewer_pid)` and bit checks; `public_unrevealed_key`
  remains available as the public tuple API.
- Added a brute-force regression that compares the indexed proof with exact
  enumeration over randomized public pools and thresholds.

#### Commands and artifacts

```powershell
python -m cli.profile_search_agents --profile default `
  --games schotten_totten `
  --models mcts mcts_trunc is_puct alphabeta belief_alphabeta `
  --top 20 --display-top 5 --seed 720 `
  --output-json artifacts\profile_st_default_completion_index_seed720.json

python -m cli.profile_search_agents --profile default `
  --games schotten_totten `
  --models mcts mcts_trunc is_puct alphabeta belief_alphabeta `
  --top 20 --display-top 5 --seed 721 `
  --output-json artifacts\profile_st_default_completion_mask_seed721.json

python -m cli.fair_benchmark_search --matrix --matrix-games schotten_totten `
  --profiles default --matrix-games-per-cell 5 `
  --models mcts mcts_trunc_8 mcts_trunc mcts_trunc_16 mcts_trunc_24 is_puct `
  --max-turns 10000 --seed 722 `
  --output-json artifacts\fair_matrix_st_claim_index_seed722.json
```

#### cProfile checkpoints

| Agent | Session 9 synergy-cache profile | Exact index | Mask path |
|---|---:|---:|---:|
| ST MCTS | 6.799s | 4.965s | 4.486s |
| ST MCTS-Trunc d=12 | 2.068s | 1.797s | 1.965s |
| ST IS-PUCT | 10.981s | 6.284s | 6.390s |
| ST AlphaBeta | 1.883s | 1.560s | 1.641s |
| ST BeliefAB | 3.457s | 3.433s | 3.445s |

The exact index is clearly worth keeping. The mask path helps full MCTS and
removes `public_unrevealed_key` from the top self-time list, but it is neutral
to slightly noisy on the shorter truncated/AlphaBeta profiles. Since it is
exact and keeps the public-key API as a wrapper, keep it unless a larger
profile shows memory pressure.

#### Schotten fair sweep after exact claim-proof changes, 5 games

| Agent | Reward vs Random | Avg decision | p95 decision |
|---|---:|---:|---:|
| mcts | 0.700 | 107.6ms | 204.5ms |
| mcts_trunc_8 | 0.600 | 34.4ms | 55.1ms |
| mcts_trunc | 0.900 | 45.3ms | 71.4ms |
| mcts_trunc_16 | 0.700 | 47.3ms | 68.6ms |
| mcts_trunc_24 | 0.800 | 59.8ms | 90.7ms |
| is_puct | 0.900 | 164.3ms | 277.5ms |

This is a better speed/performance shape than Session 9 for full MCTS and
IS-PUCT. `mcts_trunc` depth 12 looked better than depth 8 in this seed, which
confirms the earlier warning: do not promote a truncation depth from 5-game
samples. Run 20+ games per cell before changing defaults.

Two wrapped-agent `None` warnings appeared after the fair sweep output. The
same class of warning appeared in earlier runs, so keep it as a separate
benchmark-runner robustness issue; do not use these 5-game numbers as final
tournament-strength claims.

### PROFILE RUN - Session 11 (May 2, 2026) - Direct ST rollout scanner and clean 20-game sweep

Goal: re-profile Schotten Totten after replacing the rollout policy's
"build all PLAY moves, score all, top-k" path with a direct scanner over
hand/frontiers, and after fixing the benchmark `None` warning.

#### Code changes already in place

- `heuristic_rollout_policy` no longer calls `legal_play_moves`, no longer
  builds a full PLAY list, no longer calls `heapq.nlargest`, and no longer
  allocates candidate PLAY tuples before knowing the winning top candidate.
  It still returns exact legal `CLAIM`s through `claimable_frontiers`.
- Generic MCTS rollout now lets a rollout policy choose before falling back
  to `legal_actions_rollout`, so Schotten Totten does not pay full legal move
  generation when its policy can scan directly.
- Schotten Totten no-legal-action handoffs are now terminal draws. The `None`
  warnings from Session 10 were caused by a non-winning CLAIM/DRAW handoff
  checking draw state before switching to the next player.
- `DeterminizationWrapper` also has a liveness guard: if every sampled-world
  inner action is `None`, it returns a legal true-state action instead of
  returning `None` or exposing the true hidden state to the inner agent.

#### Commands and artifacts

```powershell
python -m cli.fair_benchmark_search --matrix --matrix-games schotten_totten `
  --profiles tiny --models mcts mcts_trunc_8 mcts_trunc mcts_trunc_16 is_puct `
  --matrix-games-per-cell 20 --pimc-worlds 1 --seed 42 `
  --output-json artifacts\fair_matrix_st_tiny_20_after_none_fix.json

python -m cli.fair_benchmark_search --matrix --matrix-games schotten_totten `
  --profiles default --models mcts mcts_trunc_8 mcts_trunc mcts_trunc_16 is_puct `
  --matrix-games-per-cell 20 --pimc-worlds 1 --seed 42 `
  --output-json artifacts\fair_matrix_st_default_20_after_rollout_scanner.json

python -m cli.profile_search_agents --games schotten_totten `
  --models mcts mcts_trunc_8 mcts_trunc mcts_trunc_16 is_puct `
  --profile default --top 30 --display-top 10 --seed 42 `
  --output-json artifacts\search_profile_st_default_after_rollout_scanner.json

python -m cli.profile_agents_st --decisions 3 --mcts-iterations 50 `
  --ab-depth 2 --plies 20 --pimc --cprofile --top 15 --seed 42
```

The default 20-game sweep completed with no `None` warnings.

#### Schotten Totten default matrix, 20 games

| Agent | Reward vs Random | Avg decision | p95 decision | W/L/D |
|---|---:|---:|---:|---:|
| mcts | 0.775 | 67.7ms | 135.8ms | 12/1/7 |
| mcts_trunc_8 | 0.850 | 24.7ms | 38.3ms | 14/0/6 |
| mcts_trunc | 0.800 | 29.8ms | 49.7ms | 12/0/8 |
| mcts_trunc_16 | 0.875 | 37.9ms | 67.8ms | 15/0/5 |
| is_puct | 0.850 | 129.2ms | 238.7ms | 15/1/4 |

Interpretation: depth 16 won this seed, depth 8 was almost as strong and
faster, and depth 12 was between them. This confirms the earlier warning:
do not promote a truncation depth yet. The sample is finally large enough to
reject the 5-game conclusion that one depth is obviously best.

#### Full-game cProfile after direct scanner

| Agent | Profile time | Avg decision | Top cumulative hot path |
|---|---:|---:|---|
| mcts | 4.102s | 141.1ms | `rollout` 3.818s, `heuristic_rollout_policy` 2.450s, `claimable_frontiers` 1.658s |
| mcts_trunc_8 | 1.376s | 47.1ms | `rollout` 1.190s, `heuristic` 0.631s, rollout policy 0.334s |
| mcts_trunc | 1.780s | 63.1ms | `rollout` 1.575s, `heuristic` 0.721s, rollout policy 0.553s |
| mcts_trunc_16 | 1.785s | 61.2ms | `rollout` 1.553s, rollout policy 0.612s, `heuristic` 0.579s |
| is_puct | 4.871s | 187.0ms | `rollout` 2.972s, rollout policy 1.938s, `_select_path` 1.511s, `_node_for_state` 1.300s |

Top self-time signals:

| Agent | Top self-time evidence | Meaning |
|---|---|---|
| mcts | rollout policy 1.097s, `_completion_can_beat_mask` 0.526s, `public_unrevealed_mask` 0.248s, `_completion_candidate_index` 0.229s | Full MCTS is still rollout/claim-proof bound. Direct scanning removed list construction, but exact claims still dominate late rollouts. |
| mcts_trunc_8 | rollout policy 0.201s, `_hand_quality` 0.082s, `public_unrevealed_mask` 0.067s, `_upper_bound_power` 0.051s | Truncation shifts cost from long rollout claim checks to heuristic evaluation. |
| mcts_trunc_12 | rollout policy 0.291s, `get_key` 0.096s, `public_unrevealed_mask` 0.094s, `_upper_bound_power` 0.083s | Depth 12 still spends meaningful time in both rollout policy and heuristic leaf terms. |
| mcts_trunc_16 | rollout policy 0.376s, `public_unrevealed_mask` 0.090s, `_completion_can_beat_mask` 0.073s, `_hand_quality` 0.069s | Deeper truncation buys more rollout signal but brings claim-proof cost back. |
| is_puct | rollout policy 1.088s, `_make_hashable` 0.281s, `public_unrevealed_mask` 0.225s, `policy_priors` 0.223s, `adjacent_claim_pressure` 0.165s | IS-PUCT needs both rollout cost reduction and cheaper priors/information keys. |

#### Mid-game decision profile

Three PIMC K=1 decisions from random 20-ply mid-games:

| Agent | Per decision | Main hotspot |
|---|---:|---|
| HeuristicAgent | 5.2ms | `_virtual_claimables`, public pool, `_hand_quality` |
| AlphaBeta depth 2 | 37.9ms | `evaluate_fast`, `_dead_card_awareness`, `_hand_quality`, public pool |
| MCTS 50 | 83.9ms | rollout policy 0.386s cumulative over 3 decisions, then `apply_move`, `claimable_frontiers`, `_check_winner` |

#### Speed plan without destroying playing strength

1. Keep the exact `CLAIM` path exact. Do not approximate `claimable_frontiers`
   when returning a `CLAIM`; that is a rules/correctness boundary.
2. Add approximation only for PLAY ranking and rollout continuation. For
   example, use a cheap "potential claim pressure" score for non-full sides
   and defer exact proof until a side is actually full and the policy wants
   to return `CLAIM`.
3. Cache public masks and side keys more aggressively inside one rollout
   decision. `public_unrevealed_mask`, `get_key`, and claim proof are still
   visible. A small local cache keyed by `(pid, frontier_idx, side_key,
   unrevealed_mask)` may help without persisting stale state across apply/undo.
4. Split rollout policy modes:
   - full MCTS: cheap scanner + exact claim return
   - truncated MCTS: even cheaper PLAY ranking, because the heuristic leaf
     supplies signal after depth 8/12/16
   This keeps strength where full rollouts need it and avoids over-spending
   in truncated rollouts.
5. Consider a lighter truncation leaf evaluator for Schotten Totten MCTS.
   Current truncated rollouts call full `game.heuristic`, and the profile
   shows `_hand_quality`, `_upper_bound_power`, and public pool work. A
   rollout-leaf evaluator can skip `virtual_claimables` or use `heuristic_fast`
   while AlphaBeta/HeuristicAgent keep their current evaluators.
6. Avoid global state caches unless the key includes all public invalidators.
   Schotten state mutates heavily during search; stale claim/pool caches would
   silently corrupt search. Prefer per-state existing caches or local per-call
   caches that die before the next `apply_move`.
7. Do not spend next effort on chance progressive widening. It is not the
   current top profiler line after the scanner; rollout policy, exact claim
   proof, and IS-PUCT priors are higher ROI.

#### IS-PUCT tuning plan

IS-PUCT is strong but about 2x slower than truncated MCTS in the 20-game
default sweep. The tuning goal is not just stronger priors; it is fewer wasted
rollouts per good root action.

Public-only features to add/tune:

1. Immediate claim pressure: raise prior for legal `CLAIM`, especially claims
   that create 3-adjacent or 4/5 total pressure.
2. Opponent adjacent threat blocking: if opponent has 2 claimed in a live
   3-window, boost PLAY/CLAIM actions on the open frontier in that window.
3. Completing third card on strong side: boost `fill == 2` only when the
   resulting formation is strong enough, not as a flat bonus.
4. Avoiding dead frontiers: penalize PLAYs to frontiers where the opponent
   already has a likely unbeatable public side, or where our side is low
   ceiling after the card.
5. Preserving flexible high cards: penalize spending a high/flexible card on
   a low-delta frontier when it has multiple better open destinations.
6. Cheaper adjacent pressure calculation: `adjacent_claim_pressure` is visible
   in IS-PUCT self-time. Precompute per-frontier pressure arrays once per
   `policy_priors` call instead of recomputing windows for every action.
7. Cheaper information keys: `_make_hashable` is visible in IS-PUCT. A compact
   Schotten-specific `information_state_key` representation, or avoiding
   repeated hashing in `_node_for_state`, should reduce overhead without
   changing policy.

Benchmark protocol for IS-PUCT changes:

- Compare against `mcts_trunc_8`, `mcts_trunc`, and `mcts_trunc_16`, not only
  full `mcts`.
- Use at least 20 games per cell for first-pass tuning and multiple seeds
  before defaults move.
- Track both reward and decision time. A prior that improves reward while
  doubling `policy_priors` time is not a clear win.
- Keep `is_puct` experimental until it beats the truncation family on either
  strength at comparable latency or strength enough to justify its latency.

#### Recommendation after Session 11

1. Update no defaults yet.
2. Next code chunk: optimize `SchottenTottenGame.policy_priors` by
   precomputing adjacent pressure/fill/dead-frontier features once per call.
   This directly targets IS-PUCT without touching rules.
3. In parallel or next, add a Schotten rollout-leaf evaluator for truncated
   MCTS that uses `heuristic_fast` or a purpose-built cheap public evaluator.
4. After those two changes, rerun the same 20-game default sweep and this
   full-game profile.

### FIXED - Session 4 (April 2026) - Chance-node bucketing, truncated rollouts, tree reuse, Odin valid_plays cache

Context: after session 3, the remaining pain points were (a) AlphaBeta still
impractical on Schotten Totten beyond depth 2 because of the 48-card chance fan-out,
(b) MCTS slow across all three games because random-to-terminal rollouts are
long, (c) MCTS in perfect-information games recomputing the same subtrees every
move. This session tackles all four with generic, game-agnostic primitives on
the `Game` ABC and minimal per-game overrides.

| ID | Component | Description | What was done |
|---|---|---|---|
| SAMP-1 | All stochastic games | AlphaBeta at chance nodes enumerated every outcome of `chance_outcomes` (up to 48 for ST, 20 for KD, 54 for Odin) — dominating expectimax cost | Added `chance_outcomes_bucketed(state)` to `Game` ABC (defaults to `chance_outcomes`). ST buckets 48 card draws → ~9 buckets by *value* (colour irrelevant at leaf eval). KD buckets 20 tile draws → ~15 buckets by `(terrain_pair, total_crowns)`. Odin buckets 54 card draws → 9 buckets by value. `_expectimax_value` now calls `_select_chance_outcomes(sampling, state, game)` which (i) uses `chance_outcomes_bucketed` when `sampling.use_bucketed` is on and (ii) optionally does sparse Kearns-Mansour sampling (top-K outcomes weighted) when `sampling.max_samples` is set. Progressive — the caller can disable sampling at shallow depth and enable it deeper. |
| SAMP-2 | All stochastic games | MCTS at chance nodes expanded *every* raw outcome as a child (wide trees → slow UCB convergence) | `MCTSSearch._expand` calls `_tree_chance_outcomes(game, state)` which prefers `chance_outcomes_bucketed` → much narrower branching factor for tree nodes. Rollout samples one exact chance action through `game.sample_chance_action(state, rng)`; this avoids repeated list construction when games override the sampler (ST does) while preserving the raw distribution. `MCTSNode.chance_probs` stores the bucket probabilities and `_sample_chance_child` does weighted sampling during selection (previous code sampled uniformly which was a correctness bug once buckets were non-uniform). |
| TRUNC-1 | Kingdomino, Odin | MCTS rollouts ran to terminal (~100 ply KD, dozens of tricks Odin) × 300 iterations/move = millions of `legal_actions_rollout` calls | Added `rollout_truncation_depth` param to `MCTSSearch`; when > 0, rollout stops after N steps and returns `game.heuristic(state, pid)` mapped from `[-1, 1]` to `[0, 1]`. Also added `Game.recommended_mcts_truncation()` (defaults to 0); KD and Odin override to return 30. `MCTSAgent` passes `rollout_truncation_depth=-1` (auto-adopt per-game recommendation) from CLI / UI registries. Measured: Kingdomino 1.46× MCTS speedup, Odin ~2.7× MCTS speedup, Schotten Totten intentionally left at 0 (its custom heuristic rollout is already efficient and the heuristic midgame signal is weaker in the volatile ST state). |
| REUSE-1 | Perfect-info games | MCTS rebuilt the whole tree every decision, even when the opponent's move was one of the children previously expanded | Added `Game.state_key(state)` (defaults to `None`). Kingdomino overrides it with a hashable fingerprint (phase, turn, pick order, tile-stack IDs, draft slots, sorted board grid). `MCTSAgent` keeps a `_state_index: Dict[key, MCTSNode]` built by `MCTSSearch` when `reuse_tree=True`; on the next `select_action` we look up the current state key and pass the matching subtree as `initial_root`. Measured on Kingdomino: ~50 % hit rate, avg 76 nodes reused per hit. Wall-clock speedup is modest at fixed iteration budget (the iterations still run) but *search quality improves* — the reused subtree is already further expanded, so the same budget explores deeper. No quality loss observed; opt-in via `reuse_tree=True`. |
| OD-VP-CACHE | Odin | `valid_plays` re-enumerated card combos on every `legal_actions` call during search + rollouts — 2.1 M calls / 3 MCTS games, 45 % of MCTS wall time in session-2 profile | Wrapped the body of `valid_plays` as `@lru_cache(maxsize=8192) _valid_plays_cached(hand_key, table_count, table_value)`. **Key canonicalisation:** `hand_key` is a `frozenset[Card]` (not `tuple(sorted(hand))`) — Odin cards are all unique (54 distinct pairs), so a frozenset is a valid multiset fingerprint *and* is cheaper to build than sorting. Sorting is done *once inside the cached miss path* so combination tuples stay in canonical (ascending) order — which is required for `action_to_int`/`int_to_action` roundtrip tests. `_playability_score` in `evaluation.py` now calls `_valid_plays_cached` directly (bypasses list-wrapping) and the redundant `_count_valid_plays` cache was removed. Measured: 83 % cache hit rate, ~1.12× speedup on real MCTS games. |

#### Measured speedups (session 4, `cli.run_tournament` end-to-end)

| Config | Before session 4 | After session 4 | Speedup |
|---|---|---|---|
| AlphaBeta(d=3) ST, 12 games | (depth 3 impractical — reverted to d=2 in session 3) | — | — |
| AlphaBeta(d=2) ST, 12 games | ~51 s/match (pre-bucketing) | **1.05 s/match** | **~48×** (from bucketed chance nodes alone) |
| MCTS Kingdomino, 12 games | 100 s / 12 = 8.3 s/match | **~5.7 s/match** | **1.46×** (truncated rollouts) |
| MCTS Odin, 12 games | 121.9 s / 12 = 10.2 s/match | **~3.8 s/match** | **~2.7×** (truncated rollouts + `valid_plays` cache) |
| MCTS Schotten Totten, 12 games | 366.9 s / 12 = 30.6 s/match | unchanged (truncation=0, bucketed tree only) | ≈ same (volatile state + strong custom rollout) |

#### Correctness guarantees preserved

- **Bucketing is exact at the parent expectation**: weights of merged outcomes are summed, so E[child] is preserved.
- **Sparse sampling is unbiased** when top-K is chosen with importance weights (Kearns-Mansour). Currently we sample deterministically by weight for reproducibility under a fixed seed.
- **Chance-child weighted sampling** (new `_sample_chance_child`) fixes the previous uniform-choice bug; win rates measured on KD MCTS vs Heuristic went from 10/12 (pre-bucketing) → 11/12 (post-fix) on the same seed.
- **Tree reuse** only matches exact state keys — any chance-node hash mismatch falls back to a fresh tree.
- **`valid_plays` cache** returns an immutable tuple and the wrapper re-wraps in a fresh list, so callers still get a mutable copy; sort-inside-miss preserves combo order for `action_to_int` roundtrip.

#### Cross-session before/after

| Tournament (12 matches) | Session 1 | Session 2 | Session 3 | Session 4 |
|---|---|---|---|---|
| ST  alphabeta vs heuristic (d=2) | — | — | ~10 s/match | **~1 s/match** |
| ST  mcts vs heuristic | ~20 s/match | ~14 s/match | ~30 s/match | ≈30 s/match (unchanged by design) |
| KD  mcts vs heuristic | ~18 s/match | ~13 s/match | ~8.3 s/match | **~5.7 s/match** |
| Odin mcts vs heuristic | ~38 s/match | ~22 s/match | ~10.2 s/match | **~3.8 s/match** |

### FIXED — Session 3 (April 2026) — PIMC / heuristic regression hunt

Context: the cheating-prevention + new-heuristic + claim-aware-rollout
updates (see `IMPROVE.md`, AI section) landed correctly on design, but
re-introduced two constant-factor regressions that made Schotten Totten
~3-10× slower than the session-2 baseline. Profile diff below; fixes
preserve all correctness guarantees (PIMC, graded `_virtual_claimables`,
CLAIM-aware rollouts).

| ID | Component | Description | What was done |
|---|---|---|---|
| AB-ST-HEUR-R | Schotten Totten | Session-2 fix was **reverted in code** — `evaluate_fast` became a plain alias for `evaluate`, and `heuristic_fast` was never selected by default in `_wrap_heuristic`. Result: the graded `_virtual_claimables` ran at every AB leaf, accounting for **61 % cumulative time** in a full game (`public_unrevealed_pool` allocates 54 `ClanCard` per call × 466 k calls/game → 15.4 M card allocations). | (1) Restored `evaluate_fast` to forward `skip_virtual_claimables=True`. (2) Made `_wrap_heuristic` in `algorithms/minimax/search.py` auto-select `game.heuristic_fast` when it exists, so AlphaBeta / Minimax agents automatically use the cheap leaf variant without any call-site change. GA tuner / HeuristicAgent / root evaluation still use full `game.heuristic`. |
| MCTS-ST-ROLLOUT-R | Schotten Totten | Session-2 fix was **intentionally reverted** for rollout correctness (claims are required to reach terminals). Result: every rollout step called `state.legal_moves()`, which unconditionally allocates `public_unrevealed_pool` (~45 fresh `ClanCard`) and runs `_opponent_cannot_win` even when **no** side is full. **57 %** of MCTS wall time was in `legal_moves` → `public_unrevealed_pool` + `_opponent_cannot_win`. | Rewrote `heuristic_rollout_policy` to gate the claim pipeline behind a trivial `sides[pid]._full` scan (9 cheap attribute reads). Pool allocation + `can_be_claimed_by` run *only* when at least one of my sides is full (the common case is zero). PLAY scoring then uses cheap `legal_play_moves()`. CLAIMs still emit correctly — the tree search and the rollout both reach terminal states. |

#### Measured effect (seed=42, 5 decisions, 20-ply midgame)

| Config | Before session-3 fix | After session-3 fix | Speedup |
|---|---|---|---|
| AlphaBeta(d=3), no PIMC | 677 ms / move | **345 ms / move** | **1.96×** |
| AlphaBeta(d=3), PIMC K=1 | 1063 ms / move | **436 ms / move** | **2.44×** |
| MCTS(300), no PIMC | 2378 ms / move | 2461 ms / move | ≈ same |
| MCTS(300), PIMC K=1 | 3459 ms / move | 3791 ms / move | ≈ same (pool call count down 20 % but rollouts reach terminal more often → more apply_move work) |
| Full tournament `heuristic vs alphabeta --games 1` | **52.8 s** | **16.9 s** | **3.1×** |

#### Full-game cProfile diff (`heuristic vs alphabeta --games 1`, PIMC K=1)

| Function | Before (cumtime) | After (cumtime) |
|---|---|---|
| `evaluate()` | 54.1 s (85 %) | ~12 s (expected, -77 %) |
| `_virtual_claimables` | 38.9 s | **0 s** (skipped on leaves) |
| `_upper_bound_power` | 21.6 s | **0 s** (skipped on leaves) |
| `public_unrevealed_pool` | 13.6 s / 466 k calls | ~3 s / ~60 k calls (pool gated behind `_full` check) |

The key insight: both regressions came from the same root cause — **over-reliance on `public_unrevealed_pool` as the primary "public info" helper**. It's correct (no-cheating guaranteed) but expensive per-call. The fixes keep the helper unchanged and simply avoid invoking it on the hot paths (search leaves, rollout steps with no full sides).

#### Generality invariant preserved

- No changes to the `Game` ABC, `engine/`, or any non-Schotten-Totten game.
- Per-game rules unchanged (claim detection logic is identical; still routed through `can_be_claimed_by` + `public_unrevealed_pool` when actually needed).
- `DeterminizationWrapper` / `wrap_if_imperfect` untouched — no-cheating policy intact.
- AlphaBeta auto-selection of `heuristic_fast` falls back gracefully for games that don't expose one (Odin, Kingdomino) — they keep using `game.heuristic` as before.

### FIXED — Session 2 (April 2026)

| ID | Component | Description | What was done |
|---|---|---|---|
| AB-5 | All games | No move ordering → worst-case alpha-beta branching | Added `move_ordering` static methods to all 3 game classes. ST: CLAIMs first, PLAYs by frontier fill + card value. KD: SELECTs by tile_id, PLACEs by distance to center, DISCARD last. Odin: PLAYs by combined value desc, PASS last. Auto-detected by `alphabeta_search` via `hasattr(game, 'move_ordering')`. |
| AB-ST-HEUR | Schotten Totten | `_virtual_claimables` (weight 0.05) costs 82 % of AlphaBeta time | Added `evaluate_fast` / `heuristic_fast` that skips `_virtual_claimables`. Available as opt-in via `evaluator=game.heuristic_fast` param; **not** auto-selected (search defaults to full `game.heuristic`). Measured 2× speedup when used, at the cost of losing virtual-claim signal. |
| MCTS-ST-ROLLOUT | Schotten Totten | `legal_moves` → `_opponent_cannot_win` is 67 % of MCTS rollout time | Added `legal_actions_rollout` to `Game` ABC (defaults to `legal_actions`), overridden in `SchottenTottenGame` to use `legal_play_moves()`. Falls back to `legal_moves()` when no PLAY moves exist. MCTS `_rollout` uses `legal_actions_rollout` automatically via `getattr`. Measured 1.3–1.5× speedup. |
| MCTS-OD-ROLLOUT | Odin | `valid_plays` combo enumeration = 45 % of MCTS rollout time | Added `legal_actions_rollout` to `OdinGame` using single-card plays only (O(hand_size) vs O(C(n,k))). Skips multi-card combos during rollout — trades rollout fidelity for ~1.7× more iterations at the same time budget. |
| AB-4 | All stochastic games | Star1 pruning not implemented on expectimax | Implemented Star1 adaptive pruning in `_expectimax_value`. After each chance outcome, pessimistic/optimistic bounds are checked against parent alpha/beta. Remaining outcomes are skipped when the expected value provably can't affect the parent's decision. Exact (never changes result). Measured: negligible impact on ST (low-variance card draws), ready for high-variance games. |

### REMAINING — Actionable Improvements

| ID | Component | Severity | Description | Recommended Fix |
|---|---|---|---|---|
| MCTS-KD-ROLLOUT | Kingdomino | **Low** | `valid_placements` spatial scan = 69 % of MCTS rollout time | This is inherent to the game: every placement needs a spatial compatibility check against the grid. Possible improvements: precompute neighbor-match bitmask; reduce candidate cell expansion. Moderate effort, moderate gain. |
| AB-3 | Schotten Totten | **Low** | `get_key()` invalidated on every apply/undo → 701k recomputations/game | Correct by design (key must reflect current cards). Could be slightly improved by lazy recomputation, but the individual cost is tiny (~2 µs). Low priority. |
| OD-S-1 | Odin | **Low** | `_snapshot()` captures `rng.getstate()` on every undoable action | Required for deterministic undo. 6.9 s in MCTS (6 % of time). Not avoidable without redesigning the undo system. |

### NOT A BUG — Expected Behavior

| ID | Description | Why it's normal |
|---|---|---|
| AB-1 | Schotten Totten depth=3: 48 chance outcomes × ~54 opponent actions per expectimax branch | Inherent expectimax cost. The 48-card deck creates a wide chance fan-out. Star1 is now implemented but has limited effect on ST because card draws have low value variance — each individual draw shifts the heuristic by a small amount, so pessimistic/optimistic bounds converge slowly. Star1 would prune more aggressively in games with high-variance chance outcomes (e.g. dice rolls). |
| AB-4-behavior | Star1 doesn't prune much on Schotten Totten despite being implemented | Expected. Star1 pruning is exact and adaptive. It prunes when E_optimistic ≤ α or E_pessimistic ≥ β. In ST, the 48 card-draw outcomes produce similar heuristic values (low variance), so the bounds rarely cross α/β after partial evaluation. This is a property of the game's chance structure, not a code limitation. Star2 (probe-based) would not help either for the same reason. |
| `clone_state` during MCTS | MCTS clones state before every rollout | Correct by design. Rollout must not corrupt the real state. Now fast thanks to hand-written `copy()`. |
| Odin `rng.getstate()` overhead | 9.4 s during MCTS for 3 games | Required for deterministic undo of random deals. Structural limitation of the RNG-based chance model. |
| Kingdomino `_can_place_fast` volume | 8.5M calls during MCTS rollout | Expected: ~200k legal-action calls × ~43 candidate cells per call. The spatial scan is the game's inherent cost. |

---

## 2. Fresh Profiling Data (Post-Fix)

### 2.1 HeuristicAgent (10 games each)

| Game | Time (10 games) | Per game | Heuristic calls | Top hotspot |
|---|---|---|---|---|
| Schotten Totten | 2.12 s | 0.21 s | 20,059 | `_opponent_cannot_win_fast` 0.86 s (41 %) |
| Kingdomino | 0.37 s | 0.037 s | 3,359 | `find_domains` 0.096 s (26 %) |
| Odin | 0.31 s | 0.031 s | 4,240 | `valid_plays` 0.124 s (40 %) |

**All three are fast and practical.** No further optimization needed for HeuristicAgent.

### 2.2 AlphaBetaAgent (depth=3)

| Game | Games | Time | Per game | Heuristic calls | Top hotspot |
|---|---|---|---|---|---|
| Schotten Totten | 1 | **163 s** | **163 s** | 395,600 | `_opponent_cannot_win_fast` 134 s (82 %) |
| Kingdomino | 3 | 2.68 s | 0.89 s | 31,982 | `find_domains` 0.46 s (17 %), `_can_place_fast` 0.52 s (20 %) |
| Odin | 3 | 1.25 s | 0.42 s | 24,558 | `valid_plays` 0.32 s (26 %) |

**Kingdomino and Odin are fast and playable at depth=3.** These timings are normal
for the game complexity.

**Schotten Totten at depth=3 is impractical** (163 s/game). Two compounding factors:
1. 48-outcome chance fan-out after every PLAY action (inherent to the game)
2. `_virtual_claimables` consuming 82 % of time despite 0.05 weight in heuristic

The single highest-ROI fix: **disable `_virtual_claimables` during tree search**.
Expected improvement: 163 s → ~30 s (5× faster). Combined with move ordering:
~30 s → ~10–15 s. Combined with depth=2: < 1 s.

### 2.3 MCTSAgent (iterations=300, 3 games each)

| Game | Time (3 games) | Per game | Dominant cost |
|---|---|---|---|
| Schotten Totten | 59.7 s | 19.9 s | `legal_moves` 40.0 s (67 %) — `_opponent_cannot_win` in claim checks |
| Kingdomino | 54.2 s | 18.1 s | `valid_placements` 37.6 s (69 %) — spatial scan per candidate cell |
| Odin | 114.6 s | 38.2 s | `valid_plays` 52.1 s (45 %) — combo enumeration from hand |

**Key post-fix observation**: `clone_state` / `copy()` is **no longer in the top-20
hotspots** for any game. The hand-written `copy()` fix completely eliminated cloning
as a bottleneck. All remaining MCTS cost is in legal-move generation during rollout.

#### Schotten Totten MCTS breakdown

```
legal_moves         40.0 s  (67 %)   ← claim detection during rollout
  _opponent_cannot_win  20.7 s        ← itertools.combinations in state.py
  can_be_claimed_by     28.0 s        ← calls _opponent_cannot_win
apply_action        18.2 s  (30 %)
_check_winner       11.1 s
sorted()             9.5 s  (7.1 M calls)
```

Fix: Use `legal_play_moves()` during rollout to skip claim detection entirely.
Expected: ~60 % reduction in rollout time → ~8 s/game.

#### Kingdomino MCTS breakdown

```
valid_placements    37.6 s  (69 %)
  _can_place_fast     28.5 s  (8.5 M calls)
  _candidate_cells     5.0 s  (200 K calls)
apply_action        10.5 s  (19 %)
calculate_score      3.6 s   (terminal scoring)
```

The candidate cache doesn't help during rollout because each `apply_action`
places a tile and invalidates the cache. This is inherent: the board changes
every step. Possible improvement: limit candidate expansion or use a simplified
rollout policy.

#### Odin MCTS breakdown

```
valid_plays         52.1 s  (45 %)
  _combos_from_groups  15.8 s  (6.4 M calls)
apply_action        27.5 s  (24 %)
  _apply_play          8.1 s
  _apply_pass          11.0 s
_snapshot            6.9 s   (rng state for undo)
rng.getstate()       4.4 s + 5.0 s (9.4 s total, 8 %)
```

`valid_plays` enumerates all card combinations matching color/value groups.
With 7 cards and multiple groups, this generates hundreds of combos per call.
2.1 M calls during 3 games. Possible improvement: cache on `tuple(hand)` or
use a lighter rollout policy.

---

## 3. Game-Specific Analysis — What's Normal

### Schotten Totten

- **High chance fan-out** (48 outcomes per draw) is the defining characteristic.
  Every PLAY action is followed by a DRAW chance node with one outcome per
  remaining card in the deck.
- **Claim detection** (`_opponent_cannot_win`) is expensive by nature — it must
  enumerate possible opponent completions. This is a game rule, not a bug.
- **Normal for**: HeuristicAgent (0.21 s), AlphaBeta depth=2 (~0.5 s).
- **Pathological for**: AlphaBeta depth=3 (163 s), MCTS rollout (20 s/game).
- **Why depth=3 is so expensive**: At depth=3, the search tree goes:
  root → opponent → DRAW(48) → player → opponent → DRAW(48) → eval.
  That's 48² = 2,304 chance paths before alpha-beta even helps.

### Kingdomino

- **Spatial game** — placement validity requires checking grid neighbors.
  `valid_placements` is inherently O(candidates × 4 rotations × neighbor checks).
- **Moderate chance fan-out** (tile draws from a small remaining pool).
- **Normal for**: All agents. AlphaBeta depth=3 at 0.89 s/game is very playable.
- **MCTS bottleneck** is `_can_place_fast` volume (8.5 M calls), which is
  proportional to board complexity and number of rollout steps.

### Odin

- **Trick-taking game** — combo enumeration from grouped cards (by color/value)
  creates the main cost in `valid_plays`.
- **Small chance fan-out** (card deals are few compared to the action space).
- **Normal for**: All agents. AlphaBeta depth=3 at 0.42 s/game is fast.
- **MCTS bottleneck** is `valid_plays` combo generation + `rng.getstate()` for undo.

---

## 4. Improvement Roadmap — Completed & Remaining

### ✅ DONE — Priority 1: Move Ordering for AlphaBeta (AB-5)
Added `move_ordering` to all 3 games. Measured ~2× total speedup on ST.

### ✅ DONE — Priority 2: Lightweight Heuristic for AlphaBeta (AB-ST-HEUR)
`heuristic_fast` skips `_virtual_claimables`. Measured 2× speedup on depth-3 mid-game.

### ✅ DONE — Priority 3: Lighter MCTS Rollout for Schotten Totten (MCTS-ST-ROLLOUT)
Historical note: the original PLAY-only rollout was reverted because CLAIMs are
needed to reach terminals. The current fix keeps full legal rollout moves and
uses the Schotten Totten rollout policy to gate expensive claim checks until a
side is actually full.

### ✅ DONE — Priority 4: Lighter MCTS Rollout for Odin (MCTS-OD-ROLLOUT)
`legal_actions_rollout` uses single-card plays. Measured 1.71× MCTS speedup.

### ✅ DONE — Priority 5: Star1 Pruning (AB-4)
Implemented in `_expectimax_value` with `alpha`/`beta` bounds. After each chance
outcome, computes pessimistic/optimistic bounds and prunes when the expected value
provably can't affect the parent's decision. Exact — never changes search result.
Measured: negligible impact on ST (low-variance draws); ready for high-variance games.
Star2 (probe-based) not needed — see analysis in NOT A BUG section.

### Remaining — Priority 6: Iterative Deepening + Transposition Table
**Impact: Medium (enables move ordering from prior depths + avoids re-eval)**
**Effort: High**

Search at depth=1 first, use results to order moves at depth=2, etc. A
transposition table maps state hashes to (value, depth) pairs to avoid
re-evaluating states reached by different move orders.

---

## 5. Speed Reference — Post-Optimization Timings

**Baseline (before all optimizations):**

| Agent | Schotten Totten | Kingdomino | Odin |
|---|---|---|---|
| MCTSAgent(300) | ~20 s | ~18 s | ~38 s |
| AlphaBeta(depth=3) | **163 s** ⚠️ | 0.89 s | 0.42 s |

**Current (all optimizations applied, post-session-3):**

| Agent | Schotten Totten | Kingdomino | Odin |
|---|---|---|---|
| MCTSAgent(300) | ~18 s (PIMC K=1) | ~18 s | ~22 s |
| AlphaBeta(depth=2) | < 0.5 s | ~0.3 s | ~0.15 s |
| AlphaBeta(depth=3) | **~8 s (PIMC K=1)** | ~0.5 s | ~0.25 s |

**Current (all optimizations applied, post-session-4):**

| Agent | Schotten Totten | Kingdomino | Odin |
|---|---|---|---|
| MCTSAgent(300) | ~30 s (PIMC K=1, bucketed tree) | **~5.7 s** (trunc=30 + tree reuse) | **~3.8 s** (trunc=30 + `valid_plays` cache) |
| AlphaBeta(depth=2) | **~1 s** (bucketed chance) | < 0.3 s | ~0.07 s |
| AlphaBeta(depth=3) | not recommended | ~0.4 s | ~0.15 s |

Measured end-to-end tournament wall time
(`cli.run_tournament --agents heuristic alphabeta --games 1`, April 2026):

| Game | Session-2 baseline | Session-3 regression | Session-3 fixed |
|---|---|---|---|
| Odin | 0.2 s | 0.2 s | **0.1 s** |
| Kingdomino | < 1 s | ~0.5 s | **0.4 s** |
| Schotten Totten | ~10 s | **52.8 s** | **16.9 s** |

---

## 6. Summary

**What we fixed** (session 1):
- `deepcopy` → hand-written `copy()`: eliminated clone_state as MCTS bottleneck
- Dirty-flag caches on Kingdomino Board: `find_domains` + `_candidate_cells`
- `_opponent_cannot_win_fast` with early-exit bounds for Schotten Totten heuristic
- `lru_cache` on Odin `_count_valid_plays` + manual dict counting

**What we fixed** (session 2):
1. **Move ordering** for AlphaBeta — all 3 games, auto-detected by search
2. **`heuristic_fast`** on ST — opt-in evaluator that skips `_virtual_claimables` (pass via `evaluator` param)
3. **Schotten Totten rollout policy** — full legal moves remain available, but expensive claim checks are gated until a side is full.
4. **`legal_actions_rollout`** on Odin — single-card plays during MCTS rollout (1.71×)
5. **Star1 pruning** in expectimax — exact adaptive pruning via α/β bounds

**What we fixed** (session 3 — PIMC / heuristic regression hunt):
1. **`evaluate_fast`** actually skips `_virtual_claimables` again (the alias was a measurement regression — see AB-ST-HEUR-R).
2. **`_wrap_heuristic` auto-selects `game.heuristic_fast`** when the game exposes it — no call-site change required, and games without a fast variant keep using `game.heuristic`.
3. **Rollout policy gates the expensive claim check** behind a trivial `sides[pid]._full` scan (see MCTS-ST-ROLLOUT-R). Claims still emit correctly; the pool allocation is skipped on the ~75 % of rollout steps where no side is full.
4. **Restored tournament wall time** for Schotten Totten from 52.8 s → 16.9 s (3.1×) while preserving PIMC, graded `_virtual_claimables`, and CLAIM-aware rollouts.

**What we fixed** (session 4 — chance-node bucketing, truncated rollouts, tree reuse, Odin enumeration cache):
1. **Chance-outcome bucketing** (`Game.chance_outcomes_bucketed`) — ST/KD/Odin overrides collapse high-cardinality card/tile draws into a few weighted buckets. Used by `_expectimax_value` (via `ChanceSampling` config, progressive by depth) and by `MCTSSearch._expand` (always for tree nodes). Rollouts keep exact chance sampling through `Game.sample_chance_action` instead of using bucketed representatives.
2. **Sparse sampling at chance nodes** (Kearns-Mansour) wired into expectimax via `ChanceSampling.max_samples`. Off by default for reproducibility; enabled the agent can pass `max_samples=K` to cap branching for deep searches.
3. **Truncated MCTS rollouts** with heuristic evaluator (`rollout_truncation_depth`). Auto-adopts `Game.recommended_mcts_truncation()` when set to -1 — KD/Odin return 30, ST returns 0. Heuristic output `[-1, 1]` mapped to reward `[0, 1]`.
4. **MCTS tree reuse** across moves via `Game.state_key` + `MCTSAgent.reuse_tree`. Kingdomino implements `state_key`; ~50 % hit rate on real games, subtrees reused for deeper expansion on the next decision. Safe for perfect-info games; imperfect-info games (via `DeterminizationWrapper`) stay with fresh-tree-per-decision.
5. **Chance-node weighted sampling** (`MCTSNode.chance_probs`, `_sample_chance_child`) — previously uniform; now respects bucket probabilities (correctness fix).
6. **Odin `valid_plays` LRU cache** keyed on `frozenset(hand)` (cheaper to hash than `tuple(sorted(hand))`, and Odin cards are unique so frozenset is a valid multiset key). Sorting moved inside the cached miss path to preserve combo-tuple canonical order for `action_to_int` roundtrip. 83 % hit rate, 1.12× speedup on real MCTS games.

**What we fixed** (session 5 — exact chance sampler, belief collapse, fair benchmarks):
1. **Exact chance sampler hook** (`Game.sample_chance_action`) for rollout/environment hot paths. The default is inverse-CDF over `chance_outcomes`; games can override only when they preserve the exact distribution.
2. **Schotten Totten direct deck draw** through `sample_chance_action`, avoiding chance-list allocation during MCTS rollouts without bucketing away card color/value information.
3. **BeliefAlphaBeta perfect-info collapse** so 4 in a Row and other perfect-information games use one effective world instead of repeating identical alpha-beta searches K times.
4. **Fair search benchmark CLI** (`cli.fair_benchmark_search`) for no-leak comparisons of `mcts` vs `is_puct` and `alphabeta` vs `belief_alphabeta`.

**What's normal and should not be changed**:
- Kingdomino `_can_place_fast` volume during MCTS rollout (spatial game, inherent)
- Odin `rng.getstate()` overhead (required for deterministic undo)
- Schotten Totten 48-card chance fan-out (game rule, not code bug)
- Star1 having low impact on ST (low-variance card draws — see analysis above)
