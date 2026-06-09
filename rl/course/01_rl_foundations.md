# 01 RL Foundations

## Learning Objective

Understand the vocabulary used by the rest of the course: environment, state,
observation, agent, action, legal mask, policy, reward, return, value, Q-value,
episode, exploration, exploitation, and seed.

## Implementation Files

- `engine/game/base.py`
- `engine/environment.py`
- `games/registry.py`
- `games/four_in_a_row/game.py`
- `rl/learn/common/env.py`
- `rl/learn/common/encoding.py`
- `rl/learn/experiments/exp_000_game_probe.py`

## Command To Run

```bash
python -m rl.learn.experiments.exp_000_game_probe --game four_in_a_row --seed 1
```

Repeat for every game:

```bash
python -m rl.learn.experiments.exp_000_game_probe --game schotten_totten --seed 1
python -m rl.learn.experiments.exp_000_game_probe --game kingdomino --seed 1
python -m rl.learn.experiments.exp_000_game_probe --game odin --seed 1
```

## Valid Metrics

- Whether `observation_tensor` exists.
- Whether `legal_actions_mask` exists.
- Number of distinct actions.
- Player count and game type flags.
- Stochastic/perfect-information/imperfect-information flags.
- Reward convention.

## Invalid Or Misleading Metrics

- Treating action-space size as difficulty by itself.
- Comparing raw reward across different game types without the scorecard context.
- Ignoring legal masks when evaluating a policy.
- Treating one initial-state probe as performance.

## Promotion Relevance

None. A game probe teaches the engine contract. It does not run matches and does
not produce promotion evidence.
