> Historical snapshot preserved on 28 September 2026. Dates, metrics, commands and worktree status below describe earlier work, not current instructions. Start with the [documentation index](../../README.md).

# Improvement Notes

This file tracks current priorities. Historical profiling and refactor notes
live under [docs/archive/](..).

## Current Priorities

1. Make 4IR RL scoring honest and reproducible.
2. Use the general scoring framework for all agent promotion decisions.
3. Improve RL data quality before increasing self-play.
4. Keep search benchmark labels and UI labels clean.
5. Preserve no-hidden-information guarantees for Schotten Totten and Odin.
6. Keep README and active docs compact; move deep context into focused docs.

## RL Status

The current pure 4IR `rl` policy is not promoted.

Latest fast d4-only run:

- Tactical probes: 100%.
- Policy top-1: 63.6%.
- Policy top-3: 86.1%.
- Reward vs `mcts_trunc_8_fast`: 0.400.
- Reward vs `alphabeta`: 0.500.

Artifact: `artifacts/rl_score_4ir_d4_seed2204.json`.

Conclusion: the policy is tactically useful but not strategically reliable.
Do not start plain self-play. Use search-supervised data first, then hard
gates, then neural-MCTS self-play.

See [RL.md](../../../RL.md) for the full workflow.

## RL Engineering Backlog

Priority order:

1. Add tag-level validation metrics.
2. Add confidence-weighted policy loss from action-value spread.
3. Add action-ranking loss from per-action search values.
4. Use Huber value loss for noisy search targets.
5. Generate 50k+ unique AlphaBeta d5/d6 positions.
6. Compare a small `mcts_trunc_8` teacher shard before mixing MCTS data.
7. Add neural-MCTS self-play only after supervised gates are close.

Do not judge architecture quality from d4-only data. d4 is useful for fast
iteration, but it produces many low-spread labels.

## Search Benchmarking

Current benchmark discipline:

- Prefer `cli.score_agents` for candidate promotion scorecards that need both
  strength and latency.
- Use candidate seat rotation for the selected player count; this covers
  two-player swaps and multi-player seat bias with the same scorer.
- Use fixed 4IR opening suites for deterministic games.
- Treat `--games-per-opponent` as repeats per fixed opening when an opening
  suite is active.
- Use `--shared-pair-seeds` when comparing multiple opponents.
- Treat `--profile tiny` as smoke only; scorecards mark it
  non-promotion-eligible.
- Keep `mcts_trunc_8_fast` as a smoke/search comparison, not a global truth.
- The single `heuristic` key loads promoted weights when present and otherwise
  uses code defaults.
- For single-player games, compare models on shared seeded deals independently;
  do not fabricate a two-seat match. Treat turn-cap exhaustion as a loss.
- Keep `legal_actions`, filtered non-human policy, and guarded tactical
  shortcuts separate in benchmark labels and search stats.

Canonical 4IR scoring opponents:

- `heuristic`
- `mcts_trunc_8_fast`
- `alphabeta`

## Command Checklist

Fair general scorecard:

```bash
python -m cli.score_agents \
  --game four_in_a_row \
  --candidate heuristic \
  --opponents heuristic mcts_trunc_8_fast alphabeta \
  --suite promotion \
  --profile default \
  --opening-suite standard \
  --games-per-opponent 1 \
  --seed 123 \
  --output-json artifacts/agent_score_4ir_heuristic.json
```

Legacy fair benchmark:

```bash
python -m cli.benchmark_agents \
  --game four_in_a_row \
  --agents heuristic alphabeta mcts \
  --num-players 2 \
  --games 20 \
  --seed 123
```

`--agents` is the competitor pool; `--num-players` is the number of seats in
each match. Ordered seat permutations remove fixed-seat bias.

Search benchmark matrix:

```bash
python -m cli.fair_benchmark_search \
  --matrix \
  --matrix-games four_in_a_row schotten_totten \
  --models heuristic alphabeta belief_alphabeta mcts is_puct \
  --profiles default \
  --seed 123 \
  --output-json artifacts/search_matrix.json
```

Belief-vs-diagnostic hidden-information matrix:

```bash
python -m cli.fair_benchmark_search \
  --paired-matrix \
  --matrix-games schotten_totten \
  --profiles tiny \
  --pairs belief_alphabeta:alphabeta_pimc_diagnostic is_puct:mcts_pimc_diagnostic \
  --include-diagnostics \
  --shared-pair-seeds \
  --paired-games-per-pair 2 \
  --seed 123 \
  --output-json artifacts/search_diag_st.json
```

Tournament:

```bash
python -m cli.run_tournament \
  --game four_in_a_row \
  --agents heuristic alphabeta mcts \
  --games 20 \
  --seed 123
```

Heuristic promotion:

```bash
python -m cli.promote_heuristic_config \
  --game odin \
  --suite promotion \
  --profile default \
  --seed 123 \
  --output-json artifacts/heuristic_promotion_odin.json
```

RL search-data generation and preparation:

```bash
python -m cli.generate_search_data \
  --game four_in_a_row \
  --teacher alphabeta \
  --teacher-depth 5 \
  --games 1 \
  --opening-suite standard \
  --random-openings 5000 \
  --dedupe \
  --value-temperature 0.05 \
  --seed 2200 \
  --out artifacts/search_data/4ir_ab_d5_seed2200.jsonl

python -m cli.prepare_rl_dataset \
  --inputs artifacts/search_data/4ir_ab_d5_seed2200.jsonl \
  --train-out artifacts/search_data/4ir_d5_train_seed2201.jsonl \
  --val-out artifacts/search_data/4ir_d5_val_seed2201.jsonl \
  --val-fraction 0.10 \
  --dedupe \
  --hash-split \
  --policy-temperature 0.05 \
  --tactical-targets \
  --seed 2201
```

RL search-imitation training:

```bash
python -m cli.train_search_policy \
  --game four_in_a_row \
  --data artifacts/search_data/4ir_d5_train_seed2201.jsonl \
  --validation-data artifacts/search_data/4ir_d5_val_seed2201.jsonl \
  --model-kind resnet \
  --channels 64 \
  --residual-blocks 4 \
  --epochs 40 \
  --batch-size 256 \
  --learning-rate 0.001 \
  --value-loss-weight 0.75 \
  --hard-policy-loss-weight 1.0 \
  --tactical-oversample 0 \
  --no-tactical-target-override \
  --checkpoint-dir checkpoints/4ir_resnet_d5_seed2203 \
  --seed 2203
```

RL checkpoint scoring and diagnostics:

```bash
python -m cli.score_rl_checkpoint \
  --game four_in_a_row \
  --checkpoint-dir checkpoints/4ir_resnet_d5_seed2203/four_in_a_row/best.pt \
  --dataset artifacts/search_data/4ir_d5_val_seed2201.jsonl \
  --opening-suite standard \
  --profile default \
  --seed 2204 \
  --output-json artifacts/rl_score_4ir_d5_seed2204.json

python -m cli.evaluate_rl \
  --game four_in_a_row \
  --checkpoint-dir checkpoints/4ir_resnet_d5_seed2203 \
  --dataset artifacts/search_data/4ir_d5_val_seed2201.jsonl \
  --output-json artifacts/rl_eval_4ir_d5_seed2204.json
```

## Heuristic Tuning Notes

Current rule:

- Default heuristic agents use `configs/<game>/heuristic/best_model.json` when
  present, otherwise each game's code fallback weights.
- `heuristic_tuned` checks `best_model.json`, then `latest.json`, then code
  fallback weights, while keeping an explicit tuned label for comparisons and
  UI clarity.
- Do not update `best_model.json` unless the candidate beats the previous best
  through a scoring suite.
- First promotion still needs a real scorecard; it does not fabricate a pass.
- When there is no incumbent, first promotion skips `heuristic_tuned` to avoid
  comparing the candidate to itself through latest/best fallback.

Before any GA run:

```bash
pytest tests/ -q
npm test
```

Use seat swaps and holdout validation. Avoid optimizing against a weak opponent
until the fitness saturates.

## UI and Model Labels

Keep user-facing labels conservative:

- Expose pure `rl` only for 4IR when a checkpoint exists.
- Keep `rl_tactical_guarded` out of normal UI choices.
- Keep deprecated `rl_forced` only as a diagnostic compatibility alias behind
  explicit diagnostic flags.
- Avoid exposing experimental tuned-value search variants as routine options.
- Do not expose guarded/filtered behavior as if it were a rules change. Human
  UI play should continue to use full legal actions.

## No-Hidden-Information Rule

For imperfect-information games:

- Every non-human search agent must be determinized before `select_action`.
- Evaluators must not read hidden hands or deck order.
- Belief/IS-PUCT work must use public information-state hooks.

This remains a correctness requirement, not a performance preference.

## Done Recently

- Added fixed 4IR opening suites.
- Added prepared initial-state benchmark support.
- Added pure RL hard-gate scoring.
- Added root/per-action search values to search data.
- Added dedupe, hash split, policy retargeting, and baked tactical targets.
- Added direct `best.pt` checkpoint loading for pure RL scoring.
- Added `--teacher-rollout-truncation-depth` for MCTS/IS-PUCT teacher data.
- Added general agent scoring with reward, average rank, top-reward rate,
  clean-game rate, avg latency, and p95 latency.
- Split scoring into typed scorecards, suite/case generation, registered-agent
  adapters, aggregation, and a generic seat-rotation runner.
- Added multi-player scoring support through `--num-players`.
- Added `best_model.json` preference and promotion helper for tuned heuristic
  configs.
- Hardened legacy benchmark/tournament paths to use strict seeded fair matches.
- Added scorecard integrity metadata and RL dataset provenance hash checks.
- Marked diagnostic/non-belief teacher data and non-promotion learning metrics.
- Added canonical search metadata across search, heuristic, and RL guarded
  agents.
- Added diagnostic PIMC benchmark keys for imperfect-information baseline
  comparisons.
- Shared RL provenance validation and benchmark metrics aggregation helpers.
- Added Solitaire with UI rendering, seeded deals, determinization, action
  encoding, heuristic/search hooks, and repeat-position guards.
- Added shared action-policy modes so rules, agent filtering, and tactical
  guards stay distinct.
- Updated one-player scoring/benchmarks so Solitaire loops are scored as
  losses instead of draws or engine crashes.
