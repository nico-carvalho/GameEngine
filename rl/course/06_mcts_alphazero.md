# 06 MCTS And AlphaZero

## Learning Objective

Understand MCTS visit distributions, neural leaf values, self-play data
generation, and why AlphaZero-style promotion needs arena gates.

## Implementation Files

- `agents/mcts_agent.py`
- `rl/learn/alphazero/mcts.py`
- `rl/learn/alphazero/self_play.py`
- `rl/learn/alphazero/train.py`
- `rl/learn/alphazero/arena.py`
- `rl/learn/experiments/exp_039_mcts.py`
- `rl/learn/experiments/exp_040_neural_mcts.py`
- `rl/learn/experiments/exp_050_az_selfplay.py`

## Command To Run

Plain MCTS targets:

```bash
python -m rl.learn.experiments.exp_039_mcts \
  --games 1 \
  --rows 4 --cols 4 --connect 4 \
  --mcts-iterations 16 \
  --eval-games 2 \
  --seed 20
```

Neural leaf value when a checkpoint exists:

```bash
python -m rl.learn.experiments.exp_040_neural_mcts \
  --games 1 \
  --mcts-iterations 16 \
  --checkpoint artifacts/rl_course/checkpoints_pv/four_in_a_row/latest.pt \
  --eval-games 2 \
  --seed 21
```

One AlphaZero-style self-play data pass:

```bash
python -m rl.learn.experiments.exp_050_az_selfplay \
  --games 1 \
  --mcts-iterations 16 \
  --seed 22 \
  --output artifacts/rl_course/az_selfplay_v1.jsonl
```

## Valid Metrics

- Visit distribution entropy.
- Strict paired reward for the search wrapper.
- Clean game rate.
- MCTS iterations and leaf value source.
- Arena result against the previous checkpoint once the full loop exists.

## Invalid Or Misleading Metrics

- Visit count quality as model strength.
- Self-play generation count as improvement.
- Neural-MCTS strength used to hide a weak raw value network.
- Promoting from self-play without an arena comparison.

## Promotion Relevance

Plain MCTS and self-play generation are non-promotion evidence. AlphaZero-style
promotion should only happen after arena gates and canonical scorecards pass.
