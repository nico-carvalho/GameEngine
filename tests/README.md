# Finding and running tests

Run commands from the repository root. See [validation](../docs/VALIDATION.md)
for dependencies, browser setup, installed-wheel checks and CI.

| What changed | Start with | Also check |
|---|---|---|
| Registered capabilities or imports | [Manifests](contracts/test_registries.py), [layer dependencies](contracts/test_layer_imports.py) | [Fresh process](contracts/test_profile_requests.py) |
| Game rules, undo or caches | [games](games) under the game key, [Klondike validation](games/solitaire/test_move_contract.py) | [Cross-game contracts](contracts), [optimization inventory](../docs/OPTIMIZATIONS.md) |
| Environment, seeds or configuration | [engine](engine) | [Match execution](experiments/test_match_runner.py) |
| Agent construction, sampling or statistics | [agents](agents), [GUI parity](contracts/test_play_profiles.py) | [Hidden information](contracts/test_no_cheating.py), [profiles](experiments/test_profile_search_agents.py) |
| Minimax, MCTS or genetic optimization | [algorithms](algorithms), [Minimax cache and retry](algorithms/test_minimax_modules.py) | Game-specific tactics and [search budgets](contracts/test_optimization_baseline.py) |
| Benchmarks, tournaments or promotion | [experiments](experiments) | [Arena](experiments/test_arena.py), [tournament matrix](experiments/test_tournament_factories.py), [outcomes](contracts/test_outcome_contract.py), [command line](cli) |
| Atlas campaigns, analysis or storage | [strategy](strategy) | [Reference plan](strategy/test_plan_contract.py), [Atlas browser flow](e2e/flows.spec.js) |
| Dataset, training or evaluation | [rl](rl), [publication](rl/test_dataset_publication.py), [learner capabilities](rl/test_runtime_registry.py) | [Course checks](../rl/test_rl.py), [checkpoint command](cli/test_checkpoint_scoring.py) |
| Sessions and adapters | [interface](interface) | [Socket contract](contracts/test_browser_contract.py), [Node](js), [browser](e2e) |

Use the smallest relevant selection during development. Run the full suite
before accepting a move. No marker is excluded by default.

```bash
python -m pytest -q tests/games/solitaire tests/contracts/test_solitaire_variants.py
python -m pytest -q -m multiprocess
python -m pytest -q -m torch
python -m pytest -q -m "not slow and not torch and not multiprocess"
python -m pytest -q -rs --strict-markers
```

- `slow` covers test families where at least one case took a second or more
  under coverage on the reference Windows machine. This is a selection aid.
- `multiprocess` includes fresh-interpreter and worker checks, with serial
  controls where applicable. Put helpers used by child processes in
  [support](support) and import them by their full package name.
- `torch` identifies tests requiring PyTorch. Install the RL extra for
  this selection. The CPU job runs a broader selection and also invokes
  `python -m rl.test_rl` once. The course command covers the learning ladder,
  short training loops and course documentation. Its profile, probe, audit and
  score checks overlap with [the domain tests](rl/test_rl_course.py), so
  `pytest` keeps its default discovery under this directory.

## Moving or adding cases

Keep package initializers in Python test folders so names such as
`tests.games` stay distinct from production packages. Import `FIXTURES`
from [tests.support.paths](support/paths.py) for [shared data](fixtures).
Keep Node tests directly in `js/test_*.js` and Playwright specs in `e2e/`.
Keep standalone scripts here so their public commands remain usable.

Before and after a move, capture `python -m pytest --collect-only -q` and
`python -m pytest -q -rs --junitxml=artifacts/results.xml` in the same
environment. Save the two reports separately. Map each old file and test
to its destination, retaining the class, function and parameter suffix.
Compare the full lists including duplicates, skip reasons, coverage by
package and any narrower CI selections. Check both Solitaire variants when
touching shared rules. Keep [AGENTS.md](../AGENTS.md) and CI paths current.
