# Odin Game AI

Generic board-game AI framework for search, heuristics, reinforcement
learning, benchmarking, and a browser UI.

The project supports:

- Perfect-information and imperfect-information games.
- AlphaBeta, Minimax, MCTS, IS-PUCT, heuristic, RL, and human agents.
- Strict match execution with typed errors and reproducible seeds.
- Search benchmarking, heuristic tuning, and 4 in a Row RL experiments.

## Repository Map

| Path | Purpose |
|---|---|
| `engine/` | Generic game interfaces, environment, errors, parallel match helpers. |
| `games/` | Game implementations: 4 in a Row, Schotten Totten, Kingdomino, Odin, Solitaire. |
| `agents/` | Agent wrappers and concrete player policies. |
| `algorithms/` | Minimax/AlphaBeta, MCTS, evolutionary search, shared search types. |
| `experiments/` | Tournaments, scoring, paired benchmarks, match runner, profiling helpers. |
| `rl/` | 4IR policy/value models, data conversion, checkpoint eval and scoring. |
| `cli/` | Command-line tools. |
| `interface/` | FastAPI/WebSocket browser UI and per-game renderers. |
| `configs/` | Tuned heuristic config snapshots. |
| `tests/` | Python and JavaScript regression tests. |

## Install

```bash
pip install -e .
pip install -e ".[web]"  # browser UI
pip install -e ".[rl]"   # RL training
pip install -e ".[all]"  # all optional extras
```

## Common Commands

Play from the CLI:

```bash
python -m cli.play_game --game four_in_a_row --players human alphabeta
python -m cli.play_game --game schotten_totten --players human heuristic
```

Start the browser UI:

```bash
python -m cli.serve_ui --host 127.0.0.1 --port 8000
```

Run tests:

```bash
pytest tests/ -q
npm test
```

Tune Solitaire heuristic weights with the same action-policy mode as the UI
heuristic:

```bash
python -m cli.tune_heuristic \
  --game solitaire \
  --generations 40 \
  --population 30 \
  --games-per-eval 20 \
  --workers 8 \
  --seed 8 \
  --win-speed-weight 5.0 \
  --max-turns 1000 \
  --validation-games 40 \
  --validation-seed 2000 \
  --skip-best-promotion
```

Run paired 4IR search/RL benchmarks:

```bash
python -m cli.fair_benchmark_search \
  --paired-matrix \
  --matrix-games four_in_a_row \
  --profiles default \
  --pairs rl:heuristic rl:heuristic_tuned rl:mcts_trunc_8_fast rl:alphabeta \
  --opening-suite standard \
  --shared-pair-seeds \
  --paired-games-per-pair 1 \
  --rl-checkpoint-dir checkpoints/4ir_resnet_search
```

Score any registered candidate by strength and latency:

```bash
python -m cli.score_agents \
  --game four_in_a_row \
  --candidate heuristic \
  --opponents random mcts_trunc_8_fast \
  --suite fast \
  --profile tiny \
  --output-json artifacts/agent_score.json
```

`--profile tiny` is a smoke profile, not promotion evidence. Diagnostic model
keys such as `rl_tactical_guarded`, `alphabeta_pimc_diagnostic`, and
`mcts_pimc_diagnostic` require `--include-diagnostics` and remain
non-promotion-eligible.

Run paired hidden-information diagnostics:

```bash
python -m cli.fair_benchmark_search \
  --paired-matrix \
  --matrix-games schotten_totten \
  --profiles tiny \
  --pairs belief_alphabeta:alphabeta_pimc_diagnostic is_puct:mcts_pimc_diagnostic \
  --include-diagnostics \
  --shared-pair-seeds \
  --paired-games-per-pair 2 \
  --output-json artifacts/search_diag_st.json
```

For multi-player games, add `--num-players`; the scorer rotates the candidate
through every seat and fills the other seats with the opponent model. When an
opening suite is active, `--games-per-opponent` repeats each fixed case with
new seeds.

Score an RL checkpoint:

```bash
python -m cli.score_rl_checkpoint \
  --game four_in_a_row \
  --checkpoint-dir checkpoints/4ir_resnet_search/four_in_a_row/best.pt \
  --dataset artifacts/search_data/4ir_val.jsonl \
  --opening-suite standard \
  --profile default \
  --output-json artifacts/rl_score.json
```

The dataset must come from `cli.prepare_rl_dataset --dedupe --hash-split`.
Checkpoint scoring validates the dataset provenance sidecar and file hash.

The full RL workflow lives in [RL.md](RL.md).

## Current Agent Status

| Area | Current recommendation |
|---|---|
| 4 in a Row | `alphabeta` is the correctness baseline. `mcts_trunc_8_fast` is the cheap MCTS comparison. `rl` is experimental and not promoted. |
| Schotten Totten | Use the promoted code-default `heuristic` for fast play. Use IS-PUCT variants for search comparisons. |
| Kingdomino | Use truncated MCTS profiles for practical play; stronger IS-PUCT profiles are slower validation opponents. |
| Odin | Tuned heuristic is the practical default; IS-PUCT/MCTS profiles are advanced search comparisons. |
| Solitaire | UI `heuristic` uses `guarded` action policy, and GA heuristic candidates use the same mode. UI `alphabeta` uses recommended depth 2 with `rules` actions; UI `mcts` also uses the rules baseline. Explicit `pruned` profiles remain search experiments, not UI defaults. Hidden stock/tableau cards are sampled through determinization, and turn-cap exhaustion is scored as a one-player loss. |

`rl_tactical_guarded` is a diagnostic hybrid wrapper for 4IR only. It is not a
pure RL score candidate and should not be used for promotion.

Default heuristic agents use `configs/<game>/heuristic/best_model.json` when it
exists, otherwise they use code fallback weights. The explicit
`heuristic_tuned` key can inspect `best_model.json`, then `latest.json`, then
code fallback weights. New tuned configs should update `best_model.json` only
after beating the previous best through the scoring framework.

## Core Contracts

- Every game implements the generic `Game` interface.
- `legal_actions` is the rules contract and the action set used by generic
  model selection. `rules` and `filtered` action-policy modes both keep the
  full legal set; `filtered` remains as a compatibility label for older
  profiles.
- `forced_action` is a tactical guard for selected agents/search roots, not a
  legal-action rule and not pure training evidence unless explicitly labeled.
- `pruned` is an explicit search-policy mode. It calls `search_actions` and is
  used only by profiles that opt in, such as experimental Solitaire search
  benchmark agents.
- Agents call `select_action(game, state)` and may expose `last_search_stats()`.
- Stochastic games model chance explicitly.
- Imperfect-information agents must be wrapped through determinization before
  search sees a state.
- Heuristics return values in `[-1, 1]`.
- Search and benchmark code must use public game hooks, not per-game hacks.
- Search stats use shared canonical metadata keys such as `algo`,
  `selector_mode`, `forced_action`, `single_legal_action`, `tree_reuse`,
  `chance_outcome_mode`, `rollout_truncation_depth`, `leaf_value_source`,
  `node_count`, `depth`, `completed_depth`, and `timed_out`; legacy extras stay
  available.
- MCTS requires either positive iterations or a positive time budget. If a
  positive time budget expires before expansion, it returns a legal deterministic
  fallback action and labels `zero_simulation_fallback=true`.
- Benchmarks and tournaments use strict seeded matches by default; `--lenient`
  is only for casual runs.
- Agent scoring reports playing strength, placement, and latency; speed gates
  and clean-game gates are separate from reward. The scorer uses generic
  scoring cases, rotates seats for every supported player count, and records
  case keys plus per-game opening metadata.
- Single-player scoring treats reward `> 0` as a win and reward `0` or
  turn-cap exhaustion as a loss.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the compact system design.

## Documentation

| Doc | Use it for |
|---|---|
| [RL.md](RL.md) | Current 4IR RL status, gates, data plan, and self-play rules. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System layers, extension hooks, data flow. |
| [IMPROVE.md](IMPROVE.md) | Current engineering priorities and benchmark notes. |
| [CHANGELOG.md](CHANGELOG.md) | Recent code and workflow changes. |
| [INTERFACE.md](INTERFACE.md) | Browser UI design and renderer contract. |
| [GAME_THEORY.md](GAME_THEORY.md) | Game-interface theory and modeling notes. |
| [MINIMAX.md](MINIMAX.md) | AlphaBeta/Minimax search semantics. |
| [docs/archive/](docs/archive/) | Historical plans, profiler notes, and old implementation notes. |
