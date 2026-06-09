# Contributing

Thanks for looking at the Odin Game AI framework. This document explains
the short path from a checked-out clone to a green PR.

## 1. Environment setup

Windows (PowerShell):

```powershell
& "C:\Users\<you>\anaconda3\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Unix:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

`[dev]` pulls `pytest`, `pytest-cov`, `mypy`, `ruff`, and `hypothesis` —
the four tools CI enforces. Optional extras live behind their own
marker: `[rl]`, `[llm]`, `[viz]`, `[web]`, or `[all]` for everything.

## 2. Local checks (run before pushing)

```bash
ruff check .             # lint
ruff format --check .    # formatter diff preview; drop ``--check`` to apply
mypy engine agents algorithms games
pytest -q
```

A clean run prints `320 passed, 1 skipped` (or more — test count grows
monotonically). The skipped test is the `torch`-gated RL integration
test; installing `[rl]` unlocks it locally.

## 3. Golden rules

- **Never add `# type: ignore`**. If the type system can't prove a
  property, make it explicit via an `assert`, a `TypeGuard`, or a
  `cast()` with a one-line rationale comment. Pre-existing ignores
  (T1–T3 in `REFACTOR.md`) have all been removed; reintroducing them
  is a PR-blocker.
- **Never add `print` in library code** (anything outside `cli/`,
  `visualization/`, `agents/human_agent.py`). Use
  `from engine.logging import get_logger` and log at the appropriate
  level. End-of-CLI summaries are user-facing output and stay on
  `stdout`.
- **Never probe for game hooks with `getattr`/`hasattr`**. The `Game`
  ABC now provides default implementations for `heuristic_fast`,
  `move_ordering`, `chance_outcomes_bucketed`, `state_key`,
  `default_rollout_policy`, `legal_actions_rollout`, and
  `recommended_mcts_truncation`. Call them directly.
- **Raise typed errors, not `ValueError`/`KeyError`** when the
  condition maps onto one of `engine.errors.*`. `UnknownGameError`
  multiply-inherits from `KeyError` so legacy callers still work.
- **Add a test alongside every behavioural change**. Unit tests live
  in `tests/`; property-based tests should use `hypothesis`.

## 4. Adding a new game

1. Create `games/<name>/game.py` subclassing `engine.game.Game`.
2. Register in `games/registry.py` under `_build_registry`.
3. Add CLI view / agent adapter in `interface/registry.py` if the
   web shell should render it.
4. Write at least one "seed-stable match" test and one
   `sample_determinization` invariant test (if imperfect-info).

No CLI or tool should need editing — every registered game becomes
discoverable automatically.

## 5. Adding a new agent

1. Subclass `agents.base.Agent`; implement `select_action`.
2. Populate `last_search_stats` if your agent does meaningful search.
3. Register a factory in `agents/defaults.py` under `_BUILDERS`.
4. Optional: add a profile (`AgentProfile`) if the agent has distinct
   tuning regimes.
5. Add or run a `cli.score_agents` smoke score against a cheap opponent before
   using the agent in tuning, RL, or promotion workflows.

## 6. Commit / PR etiquette

- Keep PRs small and focused. One refactor item (one `REFACTOR.md`
  section) per PR is ideal.
- Reference the `REFACTOR.md` subsection in the commit body so the
  status register (`§0`) can be ticked off.
- Never use `--no-verify`, `--force-push` to `main`, or `commit --amend`
  on a pushed commit.
- CI must be green (test matrix + lint + format + smoke). `mypy` is
  currently advisory (`continue-on-error: true`) while §5 T4–T6 lands.

See `REFACTOR.md` for the full forward-looking roadmap.
