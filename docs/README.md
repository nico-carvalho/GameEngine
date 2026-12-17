# Documentation

Start with the [installation and play guide](../README.md). All commands in
the current guides assume the repository root as the working directory.

## Current guides

| Task | Guide |
|---|---|
| Challenge a browser opponent or run an arena series | [Playing and tournaments](../README.md#tournaments-and-elo) |
| Understand the engine or register a game or agent | [Architecture](../ARCHITECTURE.md) |
| Implement a renderer or debug a live session | [Browser interface](../INTERFACE.md) |
| Understand rewards, chance and hidden information | [Game theory](../GAME_THEORY.md) |
| Interpret search scores and time limits | [Minimax and AlphaBeta](../MINIMAX.md) |
| Score agents, profile a search or tune weights | [Benchmarking](BENCHMARKS.md) |
| Run a campaign and interpret decision maps | [Strategy Atlas](../STRATEGY.md) |
| Prepare data, train a policy and evaluate a checkpoint | [RL workflow](../RL.md) |
| Work through reinforcement learning exercises | [RL course](../rl/RL_COURSE.md) |
| Test a change or check a release | [Validation](VALIDATION.md) |
| Verify caches, model settings and game behavior against 11ff0c4 | [Optimization contracts](OPTIMIZATIONS.md) |

See the [changelog](../CHANGELOG.md) for user-visible changes and the
[roadmap](../IMPROVE.md) for open research and engineering questions.

## Reports and archives

Each report describes the code, rules and budgets used on its date. Generated
artifacts and local logs referenced in the reports are outside the repository.

- **December 2026** — [Release checks and historical campaigns](VALIDATION.md#historical-campaigns),
  [integration results](reports/integration-2026-12-10.md),
  [rule and search regressions](reports/implementation-progress-2026-12-09.md),
  [session privacy](reports/packet-01-2026-12-09.md) and
  [baseline inventory](reports/candidate-baseline-2026-12-09.md).
- **October 2026** — [Solitaire latency and Kingdomino diagnostics](reports/release-followup-2026-10-01.md),
  [Odin experiments](reports/odin-solution-experiments-2026-10-01.md) and
  [codebase cleanup](reports/codebase-cleanup-2026-10-01.md).
- **September 2026** — [Baseline measurements](reports/baseline-review-2026-09-29.md),
  [profiling and performance experiments](reports/performance-followup-2026-09-30.md)
  and [earlier design records](archive/README.md).
