# 03 Value Methods

## Learning Objective

Build intuition for value learning before using neural networks: tabular
Q-learning, SARSA, Expected SARSA, and linear Q-learning.

## Implementation Files

- `rl/learn/tabular/q_learning.py`
- `rl/learn/tabular/sarsa.py`
- `rl/learn/tabular/policies.py`
- `rl/learn/linear/features.py`
- `rl/learn/linear/q_linear.py`
- `rl/learn/experiments/exp_010_tabular_q.py`
- `rl/learn/experiments/exp_011_tabular_sarsa.py`
- `rl/learn/experiments/exp_015_linear_q.py`

## Command To Run

Q-learning:

```bash
python -m rl.learn.experiments.exp_010_tabular_q \
  --episodes 100 \
  --rows 4 --cols 4 --connect 4 \
  --eval-games 2 \
  --seed 10
```

SARSA:

```bash
python -m rl.learn.experiments.exp_011_tabular_sarsa \
  --episodes 100 \
  --eval-games 2 \
  --seed 11
```

Expected SARSA:

```bash
python -m rl.learn.experiments.exp_011_tabular_sarsa \
  --expected \
  --episodes 100 \
  --eval-games 2 \
  --seed 12
```

Linear Q:

```bash
python -m rl.learn.experiments.exp_015_linear_q \
  --episodes 100 \
  --rows 6 --cols 7 --connect 4 \
  --eval-games 2 \
  --seed 13
```

## Valid Metrics

- Unique states seen.
- Average reward in strict paired evaluation.
- W/D/L against random and heuristic.
- Clean game rate.
- Seed and artifact path.

## Invalid Or Misleading Metrics

- `avg_value_player0` as strength.
- Training self-play reward as promotion evidence.
- One seed as a conclusion.
- Comparing tiny-board Q-table results directly to 6x7 production RL.

## Promotion Relevance

None. These experiments are educational. Their outputs include
`metadata.integrity.promotion_eligible=false`.
