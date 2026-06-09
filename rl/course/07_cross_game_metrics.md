# 07 Cross-Game Metrics

## Learning Objective

Choose metrics that match the engine contract for 4IR, Schotten Totten,
Kingdomino, and Odin.

## Implementation Files

- `games/registry.py`
- `rl/learn/common/game_metrics.py`
- `rl/learn/experiments/exp_000_game_probe.py`
- `rl/learn/experiments/exp_002_metric_matrix.py`
- `experiments/scoring.py`
- `experiments/scoring_types.py`

## Command To Run

Inspect all metric profiles:

```bash
python -m rl.learn.experiments.exp_000_game_probe --game four_in_a_row
python -m rl.learn.experiments.exp_000_game_probe --game schotten_totten
python -m rl.learn.experiments.exp_000_game_probe --game kingdomino
python -m rl.learn.experiments.exp_000_game_probe --game odin
```

Run a tiny cross-game smoke matrix:

```bash
python -m rl.learn.experiments.exp_002_metric_matrix \
  --games four_in_a_row,schotten_totten,kingdomino,odin \
  --models heuristic \
  --suite smoke \
  --profile tiny
```

## Valid Metrics

- 4IR: W/D/L, avg reward, tactical accuracy, policy top-k, value MAE.
- Schotten Totten: avg reward, clean game rate, belief-safe scorecards.
- Kingdomino: avg reward, avg rank, top reward rate, clean game rate.
- Odin: avg reward, avg rank, top reward rate, legal action quality.
- All games: strictness, seed, profile, diagnostic flags, latency.

## Invalid Or Misleading Metrics

- One universal metric for every game.
- Win-rate only for multiplayer general-sum games.
- Hidden-information labels from exact-state teachers.
- Tiny profile as promotion evidence.
- Unrotated seat results.

## Promotion Relevance

Cross-game metric profiles are guidance. Promotion still comes from canonical
strict scorecards and their integrity metadata.
