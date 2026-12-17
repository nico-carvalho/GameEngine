# Reinforcement Learning Workflow

4 in a Row is the RL proving ground. It is deterministic, perfect-information,
and has only seven action slots, so it is the right place to harden data,
training, validation, scoring, and promotion before moving to larger games.

Install the learning dependencies with `python -m pip install -e ".[rl]"`.
The examples use Bash line continuations. In PowerShell, join each command
onto a single line and remove the trailing backslashes.

## Runtime capabilities

[The runtime registry](rl/registry.py) supplies CLI choices. The separate
[course registry](rl/learn/common/registry.py) defines teaching exercises.

| Game | Collect | Supervised and inference | Parameter self-play | Evaluation and promotion checks |
|---|---|---|---|---|
| [Four in a Row](rl/games/four_in_a_row/adapter.py) | Yes | CNN | Yes | Yes |
| [Schotten Totten](rl/games/schotten_totten/adapter.py) | Yes | Actor-view MLP | No | No |
| Checkers, Kingdomino, Odin, both Solitaire variants | Yes | No | No | No |

Start with a [LearningSpec](rl/contracts.py) for collection. Put a new
learner under `rl/games/<game>/` and add its entry points to that spec.
Defer imports of model code until the operation runs. Keep the supervised
flag in the [game manifest](games/registry.py) aligned. The
[test adapter](tests/rl/test_runtime_registry.py) demonstrates how the same
CLI discovers a trainer. Generic `train_rl` runs a data collection demo
when the game has no self-play trainer. Promotion checks report eligibility.
Publishing a model in the agent catalogue requires a separate decision.

To check JSONL without Torch, use the same files as for training.

```bash
python -m cli.train_search_policy --game four_in_a_row --data train.jsonl --validation-data validation.jsonl --validate-only
```

This checks the supplied files, including schema, targets, masks and
overlapping positions. The Four-in-a-Row loader excludes the frozen final
corpus and its reflections. The command creates no split or checkpoint.

Generation manifests now use `search-data-generation.v3` and record
[learning_schema](rl/provenance.py) from the actual game. Variable player
counts, rule variants and game options use version 2 identities. Four in
a Row retains its board rules. The two existing checkpoint schemas and
paths stay unchanged. Seed streams still use `search-data.v2`. Old
`rl.four_in_a_row_*` and `rl.schotten_totten_mlp` imports remain available.

When merging files, `cli.prepare_rl_dataset --dedupe` keeps one row for
each canonical model input and [learning identity](rl/dataset_split.py).
The preparation manifest records `dedupe_schema=learning_identity.v1`.
Different Klondike variants, Odin score limits, player counts and codec
versions can produce identical observations. They keep separate rows.
Missing legacy fields stay unknown. The existing `model_inputs.v4` split
still groups equivalent inputs and reflected Four-in-a-Row boards together.
Keep each training run homogeneous even when preparing multiple datasets.

The runtime exposes two selection modes. `policy_only` is the existing
`inference` entry point for an observation tensor and a legal mask.
`policy_value_lookahead` evaluates successor states and is available for
Four in a Row. `make_rl` uses this second selector. Record the selector
with a result because identical weights can produce different moves.
A supervised trainer returns a `TrainingRun` with the latest checkpoint
and `epoch` and `loss` per epoch. Further metrics are optional.

## Previously measured playing-strength baseline

The previously measured pure RL policy was not strong enough for promotion. These measurements predate the September correctness and provenance fixes; they are historical metrics, not fresh evidence of current promotion eligibility.

That checkpoint was tactically competent but not strategically reliable. The
historical fast d4-only run produced:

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

These labels describe the [checkpoint evaluator](rl/games/four_in_a_row/qualification.py)
and [RL agents](agents/rl_agent.py). The public playing and benchmark catalogs
offer the eight [computer opponents](ARCHITECTURE.md#playing-profiles).

| Key | Meaning |
|---|---|
| `rl` | Pure neural 4IR policy/value agent. This is the only RL key used for scoring. |
| `rl_tactical_guarded` | Diagnostic hybrid wrapper that checks `game.forced_action()` before the network. Not a promotion candidate. |
| `rl_forced` | Historical label for guarded RL. The Python import alias `ForcedActionRLAgent` remains available. |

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
| Provenance | The deduplicated validation split has a matching hash and verified training lineage. |
| Independence | Training and validation inputs are disjoint, and the final tactical holdout is independent of both. |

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

[Generation](rl/search_data.py) validates each row before publishing. Any
`selected_action` present must be an integer index permitted by the mask.
Generation stages the JSONL and its `.generation.json` manifest in the
destination directory. It restores the previous manifest if the data
replacement fails and refuses to replace an existing dataset with zero
rows. Each rename is atomic. After an interruption between renames,
check `dataset_sha256` before using the pair. Use one writer per path.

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
- Use low `--policy-temperature` for AlphaBeta action values. A multiworld
  teacher records its normalized legal votes with `target_source=world_votes`.
  Generation deduplicates examples after deciding which outcomes can be used.
- Four-in-a-Row training records the board dimensions and connect length in
  `board_rules`. The current CNN requires a 6×7 Connect Four board. Older
  rows without board rules can be read for diagnostics. Their training
  lineage remains unverified for promotion.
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

Metric version 3 evaluates the deployed selector on the frozen final
positions and reports raw policy-head accuracy separately. A score uses
one checkpoint snapshot and records its SHA-256. The four hand-written
probes are smoke checks. Keep the final corpus out of model selection.

Qualification requires the default profile, all ten standard openings,
one game per seat and opening against each of the four declared opponents
and at least 32 distinct validation input groups. Equal effective heuristic
weights count as one baseline. Short schedules, repetitions and the tiny
profile remain useful for diagnostics. Repeating deterministic starts
does not increase independent support.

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


## Dataset and checkpoint compatibility

Both trainers check the game and its rules, observation and action codec
versions before changing a model or writing outputs. Checkpoints record
this identity under `learning_schema`.

| Game | Rules | Observation | Action codec | Learner |
|---|---:|---:|---:|---|
| Four-in-a-Row | 1 | 1 | 1 | CNN, two occupancy planes on a 6 × 7 board |
| Schotten Totten | 3 | 3 | 1 | MLP, 1,082 observation values |

Collection and mirrored position grouping support variable Four-in-a-Row
dimensions and target lengths. The CNN accepts only 6 rows, 7 columns and
a target of 4. Legacy rows lacking board rules can be read for the standard
board only. Missing lineage prevents promotion. Regenerate Schotten Totten data and
retrain when its identity is missing or incompatible.

[Position grouping](rl/dataset_split.py) uses `model_inputs.v4`. It groups
equal model inputs, including reflected Four-in-a-Row positions, before
splitting. Explicit validation files undergo the same overlap checks.
Renaming a file or changing metadata cannot make shared inputs independent.

The [checkpoint scorer](rl/games/four_in_a_row/qualification.py) checks training and
validation lineage and the [32-position final corpus](rl/data/four_in_a_row_final_v1.jsonl).
Reserve that corpus for final evaluation. A sidecar alone cannot establish
independence from previous training or self-play.

The scorer binds validation to the training file hash. Explicit development
validation may be reused only as the identical declared file with exactly
the recorded selection groups. Other external validation must be disjoint
from selection. No training or validation group may occur in the final set.
If final results have influenced development, reserve fresh evidence before
making a new strength claim. Reject illegal occupancy, gravity, terminal
positions and masks inconsistent with the board before training. Check
policy support again after tactical relabeling. A current 130-value
observation must identify the acting player at index 126 with a value of
one. Legacy 126-value rows lack this field and remain usable for diagnostics.
Qualification requires a checkpoint with verified actor inputs
(`actor_inputs_verified`) as well as independent group provenance.

Generic self-play derives fresh episode streams and uses sampled worlds for
hidden games. Four-in-a-Row neural search evaluates the acting player and
assigns complementary utility to the opponent. Regenerate affected teacher
data. Training resume is a warm start from weights. Replay and the local
bootstrap schedule restart. Course DQN metrics separate completed episodes
from truncations and leave the completed mean unavailable when none finish.
