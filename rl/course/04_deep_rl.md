# 04 Deep RL

## Learning Objective

Understand why neural bootstrapping is powerful but unstable: DQN, replay,
target networks, Double DQN, legal action masks, and opponent-perspective
targets.

## Implementation Files

- `rl/learn/dqn/models.py`
- `rl/learn/dqn/dqn.py`
- `rl/learn/dqn/double_dqn.py`
- `rl/learn/common/replay.py`
- `rl/learn/common/schedules.py`
- `rl/learn/experiments/exp_020_dqn.py`
- `rl/learn/experiments/exp_021_double_dqn.py`

## Command To Run

DQN smoke run:

```bash
python -m rl.learn.experiments.exp_020_dqn \
  --episodes 5 \
  --min-replay-size 8 \
  --batch-size 8 \
  --eval-games 2 \
  --seed 14
```

Double DQN smoke run:

```bash
python -m rl.learn.experiments.exp_021_double_dqn \
  --episodes 5 \
  --min-replay-size 8 \
  --batch-size 8 \
  --eval-games 2 \
  --seed 15
```

## Valid Metrics

- Replay updates.
- Average TD loss as a diagnostic.
- Strict paired reward against baselines.
- Clean game rate.
- Illegal-action masking behavior.
- Stability across seeds.

## Invalid Or Misleading Metrics

- Low training loss as model strength.
- Self-play reward as promotion evidence.
- DQN beating random as proof it is ready for AlphaZero self-play.
- Ignoring illegal-action masks when choosing target actions.

## Promotion Relevance

None. DQN and Double DQN are learning stages. Use them to understand sparse
rewards and bootstrapping instability, not to promote the production `rl` key.
