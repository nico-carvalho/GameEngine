# Implementation Notes

Development environment configuration and useful paths for working on this project.

---

## Environment

| Item | Value |
|------|-------|
| **OS** | Windows 10 (win32 10.0.26200) |
| **Shell** | PowerShell |
| **Language** | French (error messages, system locale) |
| **Python** | 3.9.23 (Anaconda) |
| **Python executable** | `C:\Users\nicol\anaconda3\python.exe` |
| **Git** | Not initialized in this repo |

## Paths

| Path | Description |
|------|-------------|
| `c:\Users\nicol\Desktop\Game_Engine` | Project root (workspace) |
| `C:\Users\nicol\anaconda3\python.exe` | Python interpreter |
| `C:\Users\nicol\AppData\Local\Microsoft\WindowsApps\python.exe` | Windows Store stub — **does not work**, redirects to Store |

## Running Commands

PowerShell does **not** support `&&` for chaining commands. Use `;` instead:

```powershell
# Wrong (will error):
cd c:\Users\nicol\Desktop\Game_Engine && python -m pytest

# Correct:
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m pytest
```

### Common Commands

```powershell
# Run all tests
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m pytest tests/ -v --tb=short

# Run tests with stop on first failure
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m pytest tests/ -x -v --tb=short

# Run a specific test file
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m pytest tests/test_cross_game.py -v

# Run a specific test class or method
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m pytest tests/test_cross_game.py::TestActionEncoding -v

# Profile a game (see cli/profile_game.py for flags)
# --num-games = throughput section (full random playthroughs; chance nodes resolved)
# --turns = max steps for operation benchmark warmup + cProfile (not the throughput game count)
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m cli.profile_game --game schotten_totten --num-games 1000 --seed 42

# Play a game
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m cli.play_game --game schotten_totten --players human mcts

# Train 4 in a Row RL: heuristic bootstrap, then self-play
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m cli.train_rl --game four_in_a_row --iterations 100 --games-per-iter 100 --bootstrap-iterations 20 --seed 42

# Continue the latest 4 in a Row RL checkpoint with self-play only
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m cli.train_rl --game four_in_a_row --resume --iterations 100 --games-per-iter 100 --bootstrap-iterations 0 --seed 43

# Play against the trained 4 in a Row RL agent
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m cli.play_game --game four_in_a_row --players human rl

# Stop a lingering local UI server on port 8000
Set-Location c:\Users\nicol\Desktop\Game_Engine; netstat -ano | Select-String -Pattern ':8000'
Stop-Process -Id <PID> -Force

# Run a tournament
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m cli.run_tournament --game schotten_totten --agents heuristic mcts --games 50

# Run fair no-leak search benchmarks
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m cli.fair_benchmark_search --game schotten_totten --matchup mcts --games 1 --mcts-iterations 20
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m cli.fair_benchmark_search --game four_in_a_row --matchup alphabeta --games 1 --alphabeta-depth 2 --belief-worlds 8

# Run a full-game cProfile matrix for Random vs each search model
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m cli.profile_search_agents --profile default --top 30 --display-top 8 --seed 42 --output-json artifacts\search_profile_matrix_seed42.json

# Run the fair Random-vs-model search matrix
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m cli.fair_benchmark_search --matrix --matrix-games all --profiles tiny default --matrix-games-per-cell 5 --models heuristic alphabeta belief_alphabeta mcts mcts_trunc_8 mcts_trunc mcts_trunc_16 mcts_trunc_24 is_puct mcts_pw --seed 42 --output-json artifacts\fair_matrix.json

# Run a parallel tournament
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m cli.run_tournament --game schotten_totten --agents heuristic mcts --games 50 --parallel --workers 4
```

## Project Structure

```
Game_Engine/
├── engine/          # Core ABC, environment, parallel runner, errors, logging
│   ├── game/        #   Game ABC subpackage (base/types/bucket)
│   ├── environment.py
│   ├── errors.py    #   GameEngineError hierarchy
│   ├── logging.py   #   odin.* logger shim
│   └── parallel.py
├── agents/          # Agent implementations + create_agent factory + defaults (profiles)
├── algorithms/      # Minimax, alpha-beta, MCTS (split into node/chance/rollout/search), genetic
│   └── constants.py #   Centralised tuning constants
├── games/
│   ├── registry.py  # register_game + get_game_spec (single source for CLI + UI)
│   ├── schotten_totten/   # 2-player frontier card game
│   ├── kingdomino/        # 2-4 player tile drafting
│   └── odin/              # 2-6 player climbing card game
├── experiments/     # Tournament, benchmark, evaluation metrics
│   ├── match_runner.py  # Shared run_match helper
│   └── config.py        # Typed ExperimentConfig
├── cli/             # Command-line tools (shared argparse_common + logging args)
├── rl/              # Reinforcement learning scaffolding
├── llm/             # LLM agent scaffolding
├── visualization/   # CLI renderer, match playback
├── tests/           # pytest suite (run `pytest tests/ -q` for current count)
├── infrastructure/  # Config registry, experiment logger, Elo leaderboard
├── data/            # Persistent data (configs, logs, leaderboard)
├── .github/workflows/ci.yml  # CI: ruff + mypy + pytest + smoke
├── ARCHITECTURE.md
├── CHANGELOG.md
├── CONTRIBUTING.md
├── GAME_THEORY.md
├── INTERFACE.md
├── REFACTOR.md
└── pyproject.toml
```

## Dependencies

Defined in `pyproject.toml` (build backend: `setuptools.build_meta`).
`requirements.txt` is a flat export of the runtime dependencies so
`pip install -r requirements.txt` keeps working without duplicating
version pins. Core dependency is `numpy>=1.21`. Optional groups:

| Group | Packages | Install |
|-------|----------|---------|
| `dev` | pytest, pytest-cov, mypy, ruff, hypothesis | `pip install -e ".[dev]"` |
| `rl` | torch | `pip install -e ".[rl]"` |
| `llm` | openai, anthropic | `pip install -e ".[llm]"` |
| `viz` | pygame | `pip install -e ".[viz]"` |

### Local quality checks

```powershell
# Lint + format
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m ruff check .
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m ruff format --check .

# Type check (strict overrides in pyproject.toml exempt scaffold modules)
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m mypy engine agents algorithms games experiments cli

# Tests with coverage
Set-Location c:\Users\nicol\Desktop\Game_Engine; & C:\Users\nicol\anaconda3\python.exe -m pytest tests/ --cov=engine --cov=agents --cov=algorithms --cov=games --cov=experiments --cov=cli --cov-report=term
```

These are the same checks CI runs (`.github/workflows/ci.yml`).

## Test Counts

Run `pytest tests/ -q` for the current total. Rough breakdown:

- `test_cross_game.py` — interface + GDL compliance
- `test_schotten_totten.py` + `test_schotten_deep.py`
- `test_kingdomino.py` + `test_kingdomino_deep.py`
- `test_odin.py` + `test_odin_deep.py`
- `test_engine.py`, `test_agents.py`, `test_algorithms.py`, `test_infrastructure.py`

## Key Design Decisions

1. **Action encoding uses `(state, action)` signature** — not just `(action)` — because Schotten Totten's actions reference hand indices that need resolution to card identities for consistent integer encoding.

2. **Explicit chance nodes** — mid-game randomness uses `is_chance_node` / `chance_outcomes`; hot paths sample through `sample_chance_action`, which must preserve the same distribution without necessarily materializing every outcome. `Environment` and profilers must resolve chance nodes or `legal_actions` is empty (e.g. after Schotten Totten PLAY). Initial setup can stay seeded/pre-resolved.

3. **Simultaneous moves not implemented** — no current game uses them; avoiding dead code per user request.

4. **Observation tensors are flat float lists** — compatible with any ML framework (PyTorch, TensorFlow, JAX) without adding framework dependencies.

4a. **4 in a Row has the first concrete RL trainer** — `rl/four_in_a_row_cnn.py` trains a small PyTorch CNN from 2 board planes (`mine`, `opponent`) with a 7-action policy head and scalar value head. `--bootstrap-iterations` uses the game heuristic as the action teacher; later iterations use model self-play. `--resume` loads `checkpoints/four_in_a_row/latest.pt`.

5. **Odin action space is 3634** — larger than the others because card combos use bitmask encoding (same-color: 6×511, same-value: 9×57).

6. **`heuristic_fast` is opt-in** — `_wrap_heuristic` auto-selects the cheaper variant only when the game has actually overridden it. This avoids silently degrading evaluation quality for games that don't define a lighter leaf evaluator.

7. **Performance hooks are concrete defaults on `Game`, not `hasattr` probes** — `legal_actions_rollout`, `move_ordering`, `heuristic_fast`, `sample_chance_action`, `chance_outcomes_bucketed`, `state_key`, `information_state_key`, `belief_model`, `policy_priors`, `recommended_mcts_truncation`, `default_rollout_policy` all ship with safe base-class implementations. `algorithms/` calls them unconditionally; games opt in by overriding. See `CONTRIBUTING.md` — there are **no `getattr`/`hasattr` probes for Game hooks anywhere** in the search path.

8. **Star1 pruning is exact** — `_expectimax_value` accepts optional alpha/beta. When provided, it prunes chance outcomes whose expected value provably can't affect the parent's decision. Never changes the search result.

9. **Errors are typed, not strings** — framework-visible failures raise subclasses of `engine.errors.GameEngineError`. CLIs and the web shell catch the base class; legacy `except KeyError` paths still work because `UnknownGameError` / `UnknownAgentError` multiply-inherit from `KeyError`.

10. **Library code logs, doesn't print** — `engine`, `agents`, `algorithms`, `experiments` emit via `engine.logging.get_logger(__name__)` (child of the `odin` logger). CLIs call `configure_from_args(args)` once and users control verbosity with `--verbose`/`--quiet`.

11. **`Agent` is generic** — `Agent(ABC, Generic[State, Action])`. `Environment.__init__` accepts `Sequence[Agent[Any, Any]]` under a `TYPE_CHECKING` guard so the runtime import cycle stays broken.

12. **Search observability uses `SearchStats`** — every agent has `last_search_stats() -> Optional[SearchStats]`. Non-search agents return `None`; this is the single contract the web UI and tournament logger use to report search diagnostics.

13. **Reproducibility is explicit** — `Environment(strict_reproducible=True)` refuses to run a stochastic game without a `chance_seed`, raising `ReproducibilityError`. Tournament / benchmark paths that care about determinism set this flag from `ExperimentConfig`.

14. **Belief search is not a tax on perfect-information games** — `BeliefAlphaBetaAgent` uses K sampled worlds only when `GameType.IMPERFECT_INFORMATION` is present. On perfect-information games, the default belief is the exact state, so the agent collapses to one effective world and reports that in `SearchResult.metadata["effective_num_worlds"]`.

15. **Fair search benchmarking goes through `run_match`** — `cli.fair_benchmark_search` compares `mcts` vs `is_puct` and `alphabeta` vs `belief_alphabeta` through the same no-cheating wrapper used by tournaments and the UI. Use it for search baseline timing/quality checks; keep `cli.benchmark_agents` for older direct-agent throughput checks.
16. **Profiler matrix uses full games** — `cli.profile_search_agents` runs one full `Random` vs model game per registered game/model, captures `cProfile`, and reports top cumulative/self-time functions. Use it before changing search internals so speed work targets the actual hot path.
17. **Matrix benchmarks include profiles and variants** — `cli.fair_benchmark_search --matrix` runs `Random` vs model across registered games and tiny/default/strong profiles. Use `--matrix-games-per-cell` for stronger samples without editing profile defaults. `mcts_trunc_8`, `mcts_trunc`, `mcts_trunc_16`, and `mcts_trunc_24` are experimental heuristic-truncated rollout variants; `mcts_pw` is the experimental exact-chance progressive-widening variant. Keep `mcts` as the stable UCT baseline when comparing older results.
18. **Profiler budgets match benchmark budgets** — `cli.profile_search_agents --profile tiny|default|strong|tournament` profiles one full game/model pair with the same budget family used by the benchmark matrix. Prefer `--profile default` for optimization discovery and `--profile tournament` before changing tournament defaults.
18. **Search benchmark construction is centralized** — `experiments.search_benchmarking` owns search benchmark profiles, model keys, experimental variant constants, and JSON-safe search-stat extraction. CLIs should import that module instead of duplicating `MCTSAgent(...)` / `AlphaBetaAgent(...)` construction.
