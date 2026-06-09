# Reinforcement Learning Workflow

4 in a Row is the RL proving ground. It is deterministic, perfect-information,
and has only seven action slots, so it is the right place to harden data,
training, validation, scoring, and promotion before moving to larger games.

## Current Answer

The current pure RL policy is not good enough yet.

It is tactically competent, but it is not strategically reliable. The latest
fast d4-only run produced:

| Metric | Result | Gate |
|---|---:|---:|
| Tactical probes | 100.0% | 100.0% |
| Hash-held-out policy top-1 | 63.6% | 75.0% |
| Hash-held-out policy top-3 | 86.1% | 95.0% |
| Play vs `mcts_trunc_8_fast` | 0.400 | 0.500 |
| Play vs `alphabeta` | 0.500 | 0.500 |

Artifact: `artifacts/rl_score_4ir_d4_seed2204.json`.

The d4 model can reach 0.50 vs `mcts_trunc_8_fast` and 0.55 vs AlphaBeta with a
selector sweep around `policy_weight=0.2`, but it then still fails heuristic
baselines. That is not promotion quality.

## Self-Play Decision

Do not start plain self-play yet.

Weak self-play will mostly amplify the current model's mistakes. Self-play
should start only after supervised search training produces a policy that is
stable enough to guide exploration.

Use this order:

1. Search-supervised learning.
2. Hard validation gates.
3. Neural-MCTS self-play.
4. Promotion scoring.

Neural-MCTS self-play should be an improvement step after gates are close or
passing, not a rescue path for a weak supervised policy.

## Terms

| Key | Meaning |
|---|---|
| `rl` | Pure neural 4IR policy/value agent. This is the only RL key used for scoring. |
| `rl_tactical_guarded` | Diagnostic hybrid wrapper that checks `game.forced_action()` before the network. Not a promotion candidate. |
| `rl_forced` | Deprecated compatibility alias for guarded RL. |

## Promotion Gates

All gates must pass before a checkpoint is promoted:

| Gate | Requirement |
|---|---|
| Tactical | Fixed tactical probes are 100%, and generated tactical holdout accuracy is 100% when holdout probes are present. |
| Policy | Hash-held-out top-1 >= 75% and top-3 >= 95%. |
| Heuristic | Average reward >= 0.50 vs `heuristic` on fixed openings. |
| Tuned heuristic | Average reward >= 0.50 vs `heuristic_tuned`. |
| Search | Average reward >= 0.50 vs `mcts_trunc_8_fast` and `alphabeta`. |
| Reliability | General scorecard clean-game rate is 100%. |
| Provenance | Validation data has a deduped hash-split sidecar and matching file hash. |

Do not use `rl_tactical_guarded` or `rl_forced` for these gates.

## Current Pipeline

### 1. Generate Data

Fast smoke data from AlphaBeta d4:

```bash
python -m cli.generate_search_data \
  --game four_in_a_row \
  --teacher alphabeta \
  --teacher-depth 4 \
  --games 1 \
  --opening-suite standard \
  --random-openings 1000 \
  --random-opening-min-plies 0 \
  --random-opening-max-plies 18 \
  --dedupe \
  --value-temperature 0.05 \
  --seed 2200 \
  --out artifacts/search_data/4ir_ab_d4_seed2200.jsonl
```

Use d4 for fast iteration only. It is shallow and produces many ambiguous
labels. Do not scale d4-only data and expect a strong policy.

Recommended real data target:

- 50k+ unique 4IR positions.
- AlphaBeta d5 for broad opening/midgame coverage.
- AlphaBeta d6 for harder tactical and hard-negative positions.
- Tactical generator data for wins, blocks, and immediate reply-loss traps.
- Exact dedupe and hash-held-out validation.

MCTS teacher data is supported, including truncated rollouts:

```bash
python -m cli.generate_search_data \
  --game four_in_a_row \
  --teacher mcts \
  --teacher-iterations 50 \
  --teacher-rollout-truncation-depth 8 \
  --games 1 \
  --opening-suite standard \
  --random-openings 500 \
  --dedupe \
  --seed 2300 \
  --out artifacts/search_data/4ir_mcts_trunc8_seed2300.jsonl
```

Use MCTS data only after checking that it improves validation or play gates.
It is noisier than AlphaBeta and was not clearly faster in the latest probe.

### 2. Prepare Dataset

```bash
python -m cli.prepare_rl_dataset \
  --inputs artifacts/search_data/4ir_ab_d4_seed2200.jsonl \
  --train-out artifacts/search_data/4ir_d4_train_seed2201.jsonl \
  --val-out artifacts/search_data/4ir_d4_val_seed2201.jsonl \
  --val-fraction 0.10 \
  --dedupe \
  --hash-split \
  --policy-temperature 0.05 \
  --tactical-targets \
  --seed 2201
```

Important rules:

- Use `--hash-split`; row-level random splits leak repeated deterministic 4IR
  states into validation.
- Keep the generated `.provenance.json` sidecar with the validation file;
  scoring checks that it is deduped, hash-split, held out, and hash-matched.
- Promotion-safe sidecars must have `role=validation`, `dedupe=true`,
  `hash_split=true`, `held_out=true`, `output_examples > 0`, and a matching
  SHA-256. Malformed JSON, train-only sidecars, and stale hashes are rejected.
- Use `--tactical-targets`; tactical label shaping must be baked into the JSONL
  so train, validation, and scoring use the same targets.
- Use low `--policy-temperature` for AlphaBeta action values.
- Confidence-weighted imitation transforms write a new sidecar, but those
  outputs are train-only unless a separate validation sidecar satisfies the
  promotion-safe rules above.

### 3. Train

```bash
python -m cli.train_search_policy \
  --game four_in_a_row \
  --data artifacts/search_data/4ir_d4_train_seed2201.jsonl \
  --validation-data artifacts/search_data/4ir_d4_val_seed2201.jsonl \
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
  --checkpoint-dir checkpoints/4ir_resnet_d4_seed2203 \
  --seed 2203
```

The auxiliary hard-policy loss helps with top-action agreement, but it does not
replace better data.

### 4. Score

```bash
python -m cli.score_rl_checkpoint \
  --game four_in_a_row \
  --checkpoint-dir checkpoints/4ir_resnet_d4_seed2203/four_in_a_row/best.pt \
  --dataset artifacts/search_data/4ir_d4_val_seed2201.jsonl \
  --opening-suite standard \
  --profile default \
  --seed 2204 \
  --output-json artifacts/rl_score_4ir_d4_seed2204.json
```

Checkpoint scoring uses the general agent scorecard under the hood. The output
keeps hard promotion gates, but also records average play reward, clean-game
rate, average rank, top-reward rate, average decision latency, p95 latency,
tactical holdout accuracy, policy cross-entropy/KL, value MAE, and tag-level
validation metrics when a validation dataset is supplied.

The fixed tactical probes are smoke probes. Generated tactical holdout accuracy
is the broader tactical gate when those probes are generated by the evaluator.

`--profile tiny` remains available for smoke tests, but it is marked
non-promotion-eligible.

With fixed 4IR openings, `--games-per-pair` is passed to the scorer as repeats
per opening case. This gives more samples without changing the tactical suite,
and the scorecard records case keys plus per-game opening metadata.

## Next Improvements

1. Add broader tag-level validation reports:
   `low_spread`, `opening`, `midgame`, teacher source.
2. Weight policy loss by search confidence:
   high action-value spread gets stronger policy weight; low spread gets lower
   policy weight and more value learning.
3. Add action-ranking loss from per-action search values.
4. Use Huber value loss for noisy shallow-search value targets.
5. Sweep selector `policy_weight` during scoring and record the best hard-gate
   result, without hiding the chosen value.
6. Generate the real d5/d6 dataset before judging the architecture.
7. Start neural-MCTS self-play only when supervised gates are close or passing.

## Neural-MCTS Self-Play Entry Criteria

Start neural-MCTS self-play only when:

- Tactical gate is still 100%.
- Policy top-1 is near or above 75%.
- Policy top-3 is near or above 95%.
- `rl` is at least even vs heuristic and tuned heuristic.
- Search gates are close, not collapsing.

First self-play mix:

- 70% search-supervised data.
- 30% neural-MCTS self-play data.

Do not train replay from `rl_tactical_guarded`.
Do not treat datasets from `--allow-non-belief-teacher` as clean belief-search
targets; those examples are diagnostic and marked as such.

## Diagnostics

Use lightweight RL diagnostics to inspect a checkpoint without producing
promotion evidence:

```bash
python -m cli.evaluate_rl \
  --game four_in_a_row \
  --checkpoint-dir checkpoints/4ir_resnet_d4_seed2203 \
  --dataset artifacts/search_data/4ir_d4_val_seed2201.jsonl \
  --output-json artifacts/rl_eval_4ir_d4_seed2204.json
```

Use `--tactical-guard` only to inspect the diagnostic guarded hybrid. It is not
a pure RL promotion candidate.
