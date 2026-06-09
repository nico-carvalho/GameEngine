# 05 Search Supervision

## Learning Objective

Learn why search-generated policy/value labels are stronger early targets than
pure sparse-reward self-play, and how provenance prevents validation leakage.

## Implementation Files

- `rl/search_data.py`
- `cli/generate_search_data.py`
- `cli/prepare_rl_dataset.py`
- `cli/train_search_policy.py`
- `cli/score_rl_checkpoint.py`
- `rl/four_in_a_row_score.py`
- `rl/learn/imitation/policy_imitation.py`
- `rl/learn/imitation/value_imitation.py`
- `rl/learn/experiments/exp_003_dataset_audit.py`
- `rl/learn/experiments/exp_030_search_imitation.py`
- `rl/learn/experiments/exp_035_confidence_weighted.py`

## Command To Run

Generate search data:

```bash
python -m cli.generate_search_data \
  --game four_in_a_row \
  --teacher alphabeta \
  --games 2 \
  --teacher-depth 4 \
  --random-openings 8 \
  --random-opening-max-plies 12 \
  --dedupe \
  --seed 16 \
  --out artifacts/rl_course/search_ab_d4.jsonl
```

Prepare provenance-backed train/validation splits:

```bash
python -m cli.prepare_rl_dataset \
  --inputs artifacts/rl_course/search_ab_d4.jsonl \
  --train-out artifacts/rl_course/train.jsonl \
  --val-out artifacts/rl_course/validation.jsonl \
  --dedupe \
  --hash-split \
  --seed 16
```

Audit validation data:

```bash
python -m rl.learn.experiments.exp_003_dataset_audit \
  --dataset artifacts/rl_course/validation.jsonl \
  --require-provenance
```

Train supervised policy/value:

```bash
python -m rl.learn.experiments.exp_030_search_imitation \
  --dataset artifacts/rl_course/train.jsonl \
  --epochs 1 \
  --batch-size 16 \
  --checkpoint-dir artifacts/rl_course/checkpoints_pv \
  --seed 17
```

Score the checkpoint:

```bash
python -m cli.score_rl_checkpoint \
  --checkpoint-dir artifacts/rl_course/checkpoints_pv \
  --dataset artifacts/rl_course/validation.jsonl \
  --profile default \
  --output-json artifacts/rl_course/checkpoint_score.json
```

## Valid Metrics

- Policy top-1/top-3 on held-out hash-split validation data.
- Value MAE on validation data.
- Tactical accuracy.
- Policy entropy and action-value spread buckets.
- Sample-weight distribution.
- Scorecard hard gates.
- Dataset SHA-256 provenance validity.

## Invalid Or Misleading Metrics

- Validation data made by shuffled row split after duplicates remain.
- Training loss without validation metrics.
- Missing or mismatched `.provenance.json`.
- Non-belief hidden-information teacher labels for promotion.
- Policy accuracy on labels with low teacher confidence treated as absolute truth.

## Promotion Relevance

Potentially high, but only through `cli.score_rl_checkpoint` with `profile=default`
or `profile=strong` and a valid validation provenance sidecar.
