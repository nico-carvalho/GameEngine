# Exercises

## Step 1: Probe The Contract

```bash
python -m rl.learn.experiments.exp_000_game_probe --game four_in_a_row --seed 1
```

Inspect `game_type`, `observation_tensor`, `legal_actions_mask`, and
`metric_profile`.

Common trap: treating this as performance. It is only a contract probe.

## Step 2: Run Baselines

```bash
python -m rl.learn.experiments.exp_001_random \
  --games-per-pair 2 \
  --opponent random \
  --seed 2 \
  --output artifacts/rl_course/exp_001_baselines.json
```

Inspect W/D/L, average reward, clean games, and integrity metadata.

Common trap: comparing agents without seat alternation or strict match handling.

## Step 3: Train Tiny Q-Learning

```bash
python -m rl.learn.experiments.exp_010_tabular_q \
  --episodes 100 \
  --rows 4 --cols 4 --connect 4 \
  --eval-games 2 \
  --seed 3 \
  --output artifacts/rl_course/exp_010_tabular_q.json
```

Inspect unique states and strict paired score.

Common trap: assuming a tiny-board table scales to 6x7.

## Step 4: Compare SARSA

```bash
python -m rl.learn.experiments.exp_011_tabular_sarsa \
  --episodes 100 \
  --eval-games 2 \
  --seed 4
```

```bash
python -m rl.learn.experiments.exp_011_tabular_sarsa \
  --expected \
  --episodes 100 \
  --eval-games 2 \
  --seed 5
```

Inspect stability across seeds and behavior-policy differences.

Common trap: expecting SARSA to always beat Q-learning.

## Step 5: Try Linear Q

```bash
python -m rl.learn.experiments.exp_015_linear_q \
  --episodes 100 \
  --rows 6 --cols 7 --connect 4 \
  --eval-games 2 \
  --seed 6
```

Inspect how hand-written features improve generalization.

Common trap: confusing good features with learned strategy.

## Step 6: Run DQN Smoke Checks

```bash
python -m rl.learn.experiments.exp_020_dqn \
  --episodes 5 \
  --min-replay-size 8 \
  --batch-size 8 \
  --eval-games 2 \
  --seed 7
```

```bash
python -m rl.learn.experiments.exp_021_double_dqn \
  --episodes 5 \
  --min-replay-size 8 \
  --batch-size 8 \
  --eval-games 2 \
  --seed 8
```

Inspect TD loss and strict paired score separately.

Common trap: treating lower loss as stronger play.

## Step 7: Build Search-Supervised Data

```bash
python -m cli.generate_search_data \
  --game four_in_a_row \
  --teacher alphabeta \
  --games 2 \
  --teacher-depth 4 \
  --random-openings 8 \
  --random-opening-max-plies 12 \
  --dedupe \
  --seed 9 \
  --out artifacts/rl_course/search_ab_d4.jsonl
```

```bash
python -m cli.prepare_rl_dataset \
  --inputs artifacts/rl_course/search_ab_d4.jsonl \
  --train-out artifacts/rl_course/train.jsonl \
  --val-out artifacts/rl_course/validation.jsonl \
  --dedupe \
  --hash-split \
  --seed 9
```

```bash
python -m rl.learn.experiments.exp_003_dataset_audit \
  --dataset artifacts/rl_course/validation.jsonl \
  --require-provenance
```

Inspect provenance validity, teacher label integrity, entropy, spread buckets,
sample weights, and tags.

Common trap: scoring with a validation file whose sidecar hash no longer matches.

## Step 8: Train And Score A Supervised Checkpoint

```bash
python -m rl.learn.experiments.exp_030_search_imitation \
  --dataset artifacts/rl_course/train.jsonl \
  --epochs 1 \
  --batch-size 16 \
  --checkpoint-dir artifacts/rl_course/checkpoints_pv \
  --seed 10
```

```bash
python -m cli.score_rl_checkpoint \
  --checkpoint-dir artifacts/rl_course/checkpoints_pv \
  --dataset artifacts/rl_course/validation.jsonl \
  --profile default \
  --output-json artifacts/rl_course/checkpoint_score.json
```

```bash
python -m rl.learn.experiments.exp_004_score_explainer \
  --score-json artifacts/rl_course/checkpoint_score.json
```

Inspect gates, validation metrics, and integrity metadata.

Common trap: using training data as validation data.

## Step 9: Study MCTS Targets

```bash
python -m rl.learn.experiments.exp_039_mcts \
  --games 1 \
  --mcts-iterations 16 \
  --eval-games 2 \
  --seed 11
```

Inspect generated examples separately from paired-play score.

Common trap: treating target generation count as model strength.

## Step 10: Cross-Game Metrics

```bash
python -m rl.learn.experiments.exp_002_metric_matrix \
  --games four_in_a_row,schotten_totten,kingdomino,odin \
  --models heuristic \
  --suite smoke \
  --profile tiny \
  --seed 12
```

Inspect why 4IR, hidden-information card games, and multiplayer score games need
different metrics.

Common trap: using 4IR policy top-k metrics for games without a trained policy
target dataset.
