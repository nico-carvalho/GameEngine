# Reinforcement learning through Four-in-a-Row

Follow the lessons to train and compare small agents, from value methods to
search supervision. The exercises use the engine's scoring and data APIs.
Use the [RL workflow](../RL.md) for installation, training and checkpoint
evaluation.

Treat course results as exploratory. Promotion requires an eligible strict
scorecard, verified training and validation lineage, independent final
evaluation and all [promotion gates](../RL.md#promotion-gates).

## Canonical Evaluation

The course reuses the production scoring/data APIs:

- `experiments.scoring.score_agent_keys`
- `experiments.scoring_types.Scorecard`
- `experiments.scoring_types.OpponentScore`
- `experiments.scoring_types.ScoredGame`
- `rl.four_in_a_row_score.score_four_in_a_row_checkpoint`
- `cli.prepare_rl_dataset` provenance sidecars

There is no separate course scorecard schema. Course CLIs either inspect
environment/data contracts or embed existing `Scorecard.to_dict()` payloads.

## Lessons

Read the lessons in order:

1. [RL Foundations](course/01_rl_foundations.md)
2. [Reward Hacking](course/02_reward_hacking.md)
3. [Value Methods](course/03_value_methods.md)
4. [Deep RL](course/04_deep_rl.md)
5. [Search Supervision](course/05_search_supervision.md)
6. [MCTS and AlphaZero](course/06_mcts_alphazero.md)
7. [Cross-Game Metrics](course/07_cross_game_metrics.md)
8. [Glossary](course/GLOSSARY.md)
9. [Exercises](course/EXERCISES.md)

## Course Commands

Health check:

```bash
python -m rl.test_rl
```

Compile check:

```bash
python -m compileall -q rl/learn rl/test_rl.py
```

Probe a game contract before training:

```bash
python -m rl.learn.experiments.exp_000_game_probe --game four_in_a_row --seed 1
```

Run a canonical smoke scorecard matrix:

```bash
python -m rl.learn.experiments.exp_002_metric_matrix \
  --games four_in_a_row \
  --models heuristic \
  --suite smoke \
  --profile tiny \
  --seed 1
```

Audit search-supervised data:

```bash
python -m rl.learn.experiments.exp_003_dataset_audit \
  --dataset artifacts/rl_course/validation.jsonl \
  --require-provenance
```

Explain a score JSON:

```bash
python -m rl.learn.experiments.exp_004_score_explainer \
  --score-json artifacts/rl_course/checkpoint_score.json
```

Score a supervised 4IR checkpoint for promotion-style gates:

```bash
python -m cli.score_rl_checkpoint \
  --checkpoint-dir artifacts/rl_course/checkpoints_pv \
  --dataset artifacts/rl_course/validation.jsonl \
  --profile default \
  --output-json artifacts/rl_course/checkpoint_score.json
```

## Learning Ladder

The implementation remains 4IR-first:

1. `exp_000_game_probe`: inspect the game/environment contract.
2. `exp_001_random` compares the eight [public opponents](../ARCHITECTURE.md#playing-profiles) and the historical tuned heuristic on seeded deals.
3. `exp_010_tabular_q`: tabular Q-learning on tiny 4IR.
4. `exp_011_tabular_sarsa`: SARSA and Expected SARSA.
5. `exp_015_linear_q`: feature-based linear Q-learning.
6. `exp_020_dqn`: DQN with replay and target network.
7. `exp_021_double_dqn`: Double DQN target selection.
8. `exp_030_search_imitation`: supervised policy/value imitation.
9. `exp_035_confidence_weighted`: confidence-weighted search labels.
10. `exp_039_mcts`: plain MCTS visit-target generation.
11. `exp_040_neural_mcts`: MCTS with optional neural value leaf.
12. `exp_050_az_selfplay`: one AlphaZero-style self-play data pass.

All learning-ladder outputs include `metadata.integrity.promotion_eligible=false`.

## Promotion Rules

Valid promotion evidence:

- Strict seeded scorecard output from `experiments.scoring`.
- `profile=default` or `profile=strong`, not `tiny`.
- No diagnostic model keys unless the run is explicitly diagnostic, in which case
  it is not promotion evidence.
- For 4IR RL checkpoints, `cli.score_rl_checkpoint` with a validation JSONL whose
  `.provenance.json` sidecar matches the dataset SHA-256 and marks a deduped
  hash-split held-out validation set.

Non-promotion evidence:

- Tiny profile output.
- Learning-ladder `--eval-games` output.
- Tabular, linear, DQN, MCTS-target, and self-play generation results.
- Lenient runs.
- Diagnostic RL keys such as tactical-guarded RL.
- Non-belief hidden-information teacher data.
- Search-supervised validation data without valid provenance.

## Cross-Game Scope

4IR is the only fully implemented RL ladder. Schotten Totten, Kingdomino, and
Odin are covered by metric profiles and canonical scorecards so the course can
teach which metrics are valid for deterministic, stochastic, perfect-information,
imperfect-information, zero-sum, and general-sum engines.

Use:

```bash
python -m rl.learn.experiments.exp_002_metric_matrix \
  --games four_in_a_row,schotten_totten,kingdomino,odin \
  --models heuristic \
  --suite smoke \
  --profile tiny
```

Tiny output from this command is a smoke check only.
