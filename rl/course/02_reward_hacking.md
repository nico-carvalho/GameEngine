# 02 Reward Hacking

## Learning Objective

Learn why RL systems can optimize the wrong signal and why this project separates
training diagnostics from strict promotion evidence.

## Implementation Files

- `experiments/match_runner.py`
- `experiments/scoring.py`
- `experiments/scoring_runner.py`
- `experiments/scoring_types.py`
- `rl/four_in_a_row_score.py`
- `cli/score_agents.py`
- `cli/score_rl_checkpoint.py`
- `cli/prepare_rl_dataset.py`

## Command To Run

Create a smoke scorecard:

```bash
python -m rl.learn.experiments.exp_002_metric_matrix \
  --games four_in_a_row \
  --models heuristic \
  --suite smoke \
  --profile tiny \
  --output artifacts/rl_course/heuristic_tiny_score.json
```

Explain why it is not promotion evidence:

```bash
python -m rl.learn.experiments.exp_004_score_explainer \
  --score-json artifacts/rl_course/heuristic_tiny_score.json
```

## Valid Metrics

- `metadata.integrity.strict`
- `metadata.integrity.strict_reproducible`
- `metadata.integrity.fair_wrapping`
- `metadata.integrity.promotion_eligible`
- Clean game rate.
- Hard gates.

## Invalid Or Misleading Metrics

- Tiny profile results as promotion proof.
- Lenient runs.
- Missing dataset provenance for supervised RL.
- Self-play reward curves.
- Diagnostic RL keys without diagnostic labeling.
- Non-belief hidden-information teacher data.

## Promotion Relevance

High concept relevance, but no direct evidence. Promotion relevance is decided by
the canonical scorecard integrity metadata and gates, not by course output names.
