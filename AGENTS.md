# Working on Game Engine

Start with the row for the task and read the indicated tests. [Architecture](ARCHITECTURE.md) and the [current guides](docs/README.md) describe the public workflows. Dated reports record earlier experiments.

| Change | Entry points | Focused tests |
|---|---|---|
| Registry or dependency | [Capabilities](games/registry.py), [models](agents/model_catalog.py), [profiler](experiments/search_profile_runner.py) | [Manifests](tests/contracts/test_registries.py), [imports](tests/contracts/test_layer_imports.py), [profiles](tests/contracts/test_profile_requests.py) |
| Rules, state or new game | [Games](games), [registry](games/registry.py), [Game](engine/game/base.py) | Game tests, [cross-game](tests/contracts/test_cross_game.py), [isolation](tests/contracts/test_state_isolation.py) |
| Klondike variants | [Rules](games/solitaire/rules.py), [state](games/solitaire/state.py), [mutation](games/solitaire/game.py), [tactics](games/solitaire/tactics.py) | [Moves and masks](tests/games/solitaire/test_move_contract.py), [variants](tests/contracts/test_solitaire_variants.py) |
| Search, pruning or reuse | [Action policies](engine/action_policy.py), [Minimax](algorithms/minimax/search.py), [MCTS](algorithms/mcts/search.py) | [Boundaries](tests/algorithms/test_search_boundaries.py), [semantics](tests/algorithms/test_search_semantics.py), [timeouts](tests/algorithms/test_search_unwinding.py), [root scores](tests/algorithms/test_minimax_modules.py) |
| Model, weights or profile | [Catalogue](agents/model_catalog.py), [factory](agents/factory.py), [weights](agents/weights.py), [profiles](agents/profiles.py), [benchmarks](experiments/search_benchmarking.py) | [GUI parity](tests/contracts/test_play_profiles.py), [agents](tests/agents/test_agent_selection.py), [baseline](tests/contracts/test_optimization_baseline.py) |
| Batch execution | [Match](experiments/match_runner.py), [arena](experiments/arena.py), [parallel](experiments/parallel.py), [tournament CLI](cli/run_tournament.py) | [Arena](tests/experiments/test_arena.py), [match runner](tests/experiments/test_match_runner.py), [processes](tests/experiments/test_tournament_streams.py), [CLI matrix](tests/experiments/test_tournament_factories.py) |
| Private information | [Determinization](agents/determinization.py), actor observations and [adapters](interface/adapters) | [Hidden information](tests/contracts/test_no_cheating.py), [CLI](tests/cli/test_cli_privacy.py), [sessions](tests/interface/test_live_updates.py) |
| Browser | [Protocol](interface/protocol.py), [sessions](interface/game_session.py), [client](interface/static/app.js) | [Socket contract](tests/contracts/test_browser_contract.py), [Node](tests/js), [browser](tests/e2e) |
| Scoring or Atlas | [Scoring](experiments/scoring.py), [plan](strategy/planning.py), [campaign](strategy/runner.py), [analysis](strategy/analysis.py), [claims](strategy/claims.py), [publication](strategy/publication.py) | [Scoring](tests/experiments/test_scoring.py), [confirmation](tests/strategy/test_atlas_confirmation.py), [publication](tests/strategy/test_atlas_publication.py) |
| Learner or checkpoint | [Capabilities](rl/registry.py), [contracts](rl/contracts.py), [implementations](rl/games) | [Runtime registry](tests/rl/test_runtime_registry.py), [compatibility](tests/rl/test_schema_compatibility.py) |
| Learning data | [Collection](rl/search_data.py), [schema](rl/provenance.py), [splits](rl/dataset_split.py) | [Publication](tests/rl/test_dataset_publication.py), [search data](tests/rl/test_search_data.py), [learning contract](tests/rl/test_learning_contract.py) |

## Preserve behavior

- Keep legal moves in the game and tactical filtering in explicit action policies. Check both [Klondike variants](tests/contracts/test_solitaire_variants.py) for changes to shared Solitaire code.
- Consult the [optimization inventory](docs/OPTIMIZATIONS.md). Identify the cache owner, key, lifetime and invalidation paths. Compare cold, warm, cloned and restored states, including sibling branches after undo and exceptional search exits.
- For model changes, compare the arena, both tournament modes and the playing benchmark profile against [web presets](interface/registry.py). Preserve seeds, weights, rollout policies and effective budgets. Compare like profiles. State any intended rule, budget or schema change explicitly.
- Use `run_match` for batch experiments. Check acting player, spectator and history separately for live sessions. Keep private data out of shared logs. Check saved data compatibility and Atlas source fingerprints before moving files.

## Verify

Use the [test map and markers](tests/README.md). Run focused tests first, for example `python -m pytest -q tests/contracts/test_optimization_baseline.py tests/contracts/test_state_isolation.py`. Include a regression for a reproduced defect. Compare deterministic traces separately from timing measurements. Review any baseline difference before changing a fixture.

For web changes, run `npm test` and `npm run test:e2e` with the [validation setup](docs/VALIDATION.md). Keep this map current when paths change.
