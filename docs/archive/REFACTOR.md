# Refactor Plan — April 2026 (post-session-5)

A **forward-looking** senior-review plan for the Odin Game AI codebase.

The sessions-1–4 technical-debt register that used to live in this file
has been mostly worked off in session 5 (see **§0 Completed register**
at the bottom for a close-out). What remains — and what this plan
focuses on — is the gap between *"works, has tests, is readable"* and
*"feels like a real production codebase a senior would sign off on"*.

> **Scope**: `engine/`, `algorithms/`, `agents/`, `games/`, `cli/`,
> `experiments/`, `interface/` (shell routing, not rendering),
> `tests/`, `pyproject.toml`, and top-level docs. The `visualization/`
> CLI renderers and the JavaScript renderers under `interface/static/`
> are out of scope here.
>
> **Baseline** (April 2026): 104 Python files, ~13.4 k LOC,
> **320 pytest passed + 1 skipped** in ~2.5 s, `mypy` configured but
> only run manually, no CI.

Findings are grouped by **theme**, each with a concrete fix, a rough
effort estimate, and any blocking dependency. Priority buckets:

- **P1 — Should land before any new feature**: correctness, CI, error
  policy, logging. Cheap and high-ROI.
- **P2 — Production polish**: typing, observability, config, further
  modularisation. Medium effort, paid back on the next feature.
- **P3 — Long-horizon / growth-driven**: package splits, property
  tests, API extensions. Do when triggered by product pressure.

Effort is time-for-a-single-maintainer; each item is designed to land
in one commit. Final ordering is in **§12**.

---

## 1. Correctness & contracts (P1)

The codebase trusts its callers a lot. The game ABC contracts that
didn't exist at session-4 time (probability sums, Heuristic range,
tree-reuse safety) are now *almost* stated — they're still not
*checked*. Silent contract breaks will bite the first time someone
adds a fourth game.

| # | Location | Issue | Fix | Effort |
|---|---|---|---|---|
| C1 | `engine/game.py::Game.chance_outcomes_bucketed` | Docstring says `sum(p) == 1`, but `_expectimax_value` / `MCTSSearch._sample_chance` silently absorb any normalisation drift. | Add a `__debug__`-gated assertion inside `bucket_outcomes` helper: `assert abs(sum(p) - 1.0) < 1e-6`. No prod-path cost (stripped under `-O`). | 15 min |
| C2 | `engine/game.py::Game.heuristic` contract | Docstring says return `[-1, 1]`. `HEURISTIC_VALUE_MIN / MAX = -1 / 1` in `algorithms/constants.py` *hard-codes* this for Star1. Nothing enforces it per-game. | Class-level `Game.HEURISTIC_RANGE: Tuple[float, float] = (-1.0, 1.0)`; Star1 reads it from the game. Add a cross-game test that samples 100 states per game and asserts bounds. | 45 min |
| C3 | `algorithms/mcts/node.py::MCTSNode.ucb1` | Dereferences `self.parent.visit_count` with no null check. Only safe because callers never call it on the root. Invariant undocumented. | `assert self.parent is not None, "ucb1 called on root"` + docstring note. | 10 min |
| C4 | `algorithms/mcts/search.py::MCTSSearch.search` tree-reuse path | When `initial_root` is reused, we top up `untried_actions` from the current `legal_actions` but never verify the subtree came from the *same world*. Silent correctness risk on imperfect-info games whose `state_key` is weak. | Add a debug assert comparing `{c.action for c in root.children} ⊆ legal_actions` + refuse tree reuse when `GameType.IMPERFECT_INFORMATION in game.game_type` unless `MCTSAgent(allow_imperfect_reuse=True)`. | 45 min |
| C5 | `algorithms/minimax/search.py::ChanceSampling` + Star1 interaction | When `subsample` down-samples K outcomes, `remaining_prob` starts at the sampled total rather than 1.0. Star1 bounds are technically correct but rely on the invariant. No test guards it. | New unit test `tests/test_star1_with_sampling.py`: exact vs K→n sampled expectation agree to 1/√K. | 45 min |
| C6 | `engine/environment.py::Environment.run` — illegal action handling | On illegal action, loop breaks and returns zero rewards — silent failure unless `verbose=True`. Any RL loop training against this gets noisy labels. | Introduce `class IllegalActionError(ValueError)` in `engine/errors.py`; raise by default; accept `strict=False` flag to preserve current behaviour (for `verbose=True` shell). Add `logging.warning` either way. | 45 min |
| C7 | `engine/environment.py::Environment.run` — turn exhaustion | `turn < self.max_turns` hit is silent. Should be a loud signal ("bug in `is_terminal` or infinite loop"). | Raise `MaxTurnsExceeded(game_name, max_turns)`. Default `max_turns=10_000` stays but clearly documented as a safety cap, not a design parameter. | 20 min |

**Total**: ~3.5 h. Low risk, high signal when things drift.

---

## 2. Error-handling policy & exception hierarchy (P1)

The codebase has **zero** custom exception classes and uses
`raise ValueError(...)` at a handful of entry points. Meanwhile the
shell has two `except Exception` blocks (`interface/server.py:109, 137`)
that hide bugs. Illegal moves in `Environment` just `break` the loop.
That's an inconsistent story: loud in some places, silent in others,
with no way for upstream code to tell *what* failed.

**Fix**: add a small `engine/errors.py` module:

```python
class GameEngineError(Exception):
    """Base for all framework errors."""

class IllegalActionError(GameEngineError):
    def __init__(self, player_id, action, legal): ...

class UnknownGameError(GameEngineError, KeyError):
    """Raised by games.registry.get_game_spec."""

class UnknownAgentError(GameEngineError, KeyError):
    """Raised by agents.defaults.create_agent."""

class AgentTimeoutError(GameEngineError):
    """Agent.select_action exceeded wall-clock budget."""

class MaxTurnsExceeded(GameEngineError): ...
```

Then:

- `engine/environment.py`: raise `IllegalActionError` / `MaxTurnsExceeded`.
- `games/registry.py::get_game_spec`: raise `UnknownGameError` (drop-in
  replacement — inherits `KeyError` so existing `except KeyError` still
  catches it).
- `agents/defaults.py::create_agent`: raise `UnknownAgentError`.
- `interface/server.py`: narrow the two broad `except Exception` to
  `except GameEngineError as exc: log.warning(...)` + `except Exception:
  log.exception("unexpected")` (still caught, but no longer silent).

**Effort**: 1.5 h. **Dependency**: C6, C7 land in the same commit.
**Test coverage**: new `tests/test_errors.py` checking each entry point
raises the right subclass.

---

## 3. Logging & observability (P1)

**Current state**: 18 files contain `print(...)` (CLIs,
`engine/environment.py`, `experiments/tournament.py`,
`algorithms/evolutionary/genetic.py`, `agents/human_agent.py`,
RL training loop, visualization). Only `interface/server.py` uses the
`logging` module. This is fine today because everything runs from a
TTY, but:

- Tournament output is impossible to capture or filter by level.
- `pytest -s` doesn't suppress library `print`, meaning test output is
  noisy.
- Library code (`engine.environment`, `experiments.tournament`,
  `algorithms.evolutionary.genetic`) printing directly is a clear
  library/application boundary violation.

**Fix (two commits)**:

1. **Library side**: a one-file `engine/logging.py` shim with
   `get_logger(name: str) -> logging.Logger` (plus a module constant
   `DEFAULT_LOG_FORMAT`). All *library* code (anything not under `cli/`)
   replaces `print(msg)` with `log.info(msg)` / `log.debug(msg)` /
   `log.warning(msg)`.
2. **CLI side**: every `cli/*.py` top-of-`main` adds a
   `configure_logging(verbose=args.verbose)` call that attaches a
   `StreamHandler` at INFO or DEBUG. CLIs can still `print()` their own
   user-facing summary (end-of-tournament table, GA best individual);
   only *progress / diagnostic* output moves to `logging`.

**Benefit**: `caplog` in tests becomes the standard way to assert on
warnings; `--verbose` / `--quiet` CLI flags work uniformly; the shell
and the framework finally share a log pipeline.

**Effort**: 2.5 h (~30 min for the shim + 2 h spread across CLIs).
**Risk**: zero — purely additive; `print`s are replaced one file at a
time.

---

## 4. Agent observability API (P2)

The shell has no way to display "MCTS is thinking: 300/1000
iterations, current best action = play(7♣)" because **MCTS / AlphaBeta
don't expose any stats**. Same blocker for the analysis CLIs
(`cli/benchmark_agents.py` already prints per-move timing, but nothing
internal).

**Fix**: extend `agents/base.py::Agent` with an optional hook:

```python
@dataclass(frozen=True)
class SearchStats:
    label: str                  # "MCTS", "AlphaBeta", "Heuristic"
    iterations: int             # rollouts / node expansions / 0 for heuristic
    elapsed_sec: float
    principal_variation: Optional[List[Any]] = None  # PV (AlphaBeta) or top-action path (MCTS)
    root_value: Optional[float] = None               # best root child value
    extra: Dict[str, Any] = field(default_factory=dict)

class Agent(ABC):
    ...
    def last_search_stats(self) -> Optional[SearchStats]:
        """Return stats from the most recent ``select_action`` call.

        Default: ``None``. Search-based agents override.
        """
        return None
```

- `MCTSAgent`: populate `iterations` = observed iteration count,
  `root_value = best_child.average_reward(root_player)`, `principal_variation`
  = greedy walk from the root.
- `AlphaBetaAgent`: populate `extra["depth"]`, `principal_variation` =
  the PV reconstructed from the transposition store (once it exists —
  **M-B + future TT**).
- Shell (`interface/game_session.py`) reads `last_search_stats()` after
  each AI move and ships it over the WebSocket for the "thinking"
  indicator.

**Effort**: 1.5 h for the hook + MCTS/AlphaBeta wiring; 1 h more to
surface in the shell. **Risk**: zero — pure extension. **Depends on**
logging (§3) for a clean message channel.

---

## 5. Typing hardening (P2)

`pyproject.toml` declares `disallow_untyped_defs = true`, but:

| # | Location | Issue | Fix |
|---|---|---|---|
| T1 | `algorithms/minimax/search.py:308, 311` | `# type: ignore[operator]` around Star1 alpha/beta comparisons — Optional[float] vs float. | Normalise `alpha` / `beta` to non-Optional at the `_alphabeta_{max,min}` → `_expectimax_value` boundary. |
| T2 | `algorithms/evolutionary/genetic.py:142` | `# type: ignore[return-value]` on `GeneticOptimizer.run`. | Narrow return annotation to `Individual` (the only type actually returned); `best_ever` is typed `Optional[Individual]` only because of the loop-not-started path — handle that with `assert best_ever is not None`. |
| T3 | `games/kingdomino/tiles.py:139` | `# type: ignore[assignment]` on the orientation cache. | `TypedDict` or simply `Dict[int, Tuple[Tile, Tile, Tile, Tile]]`. |
| T4 | `agents/base.py::Agent.select_action(self, game: Game, state: Any) -> Any` | `Any` × 2 at the framework boundary means the entire type system has a hole there. | `Game` is already generic in `State, Action` — propagate: `def select_action(self, game: Game[State, Action], state: State) -> Action`. Requires making `Agent` generic too. |
| T5 | Many `Any` in `algorithms/mcts/*.py`, `engine/parallel.py` | Consequence of T4: once `State`/`Action` are TypeVars, a lot of `Any` vanishes. | Do in the same commit as T4. |
| T6 | `pyproject.toml` mypy config | No `strict = true`. No `[[tool.mypy.overrides]]` to progressively tighten. | Add `strict_optional = true`; gate the four non-green modules under overrides; enable strict mode file-by-file as the typing debt is paid down. |
| T7 | CI doesn't run mypy. | See §6. | |

**Effort**: T1–T3 ≈ 1 h; T4+T5 ≈ 3 h (touches every agent +
search file, but mechanical); T6 = 15 min.

**Payoff**: a contributor who breaks the action/state contract
(e.g. returns a tuple where a dataclass was expected) gets a typed
error instead of a runtime `KeyError` six function calls deep.

---

## 6. CI & local quality gates (P1)

No `.github/workflows/`. `mypy` is configured but only run ad-hoc.
Ruff / black / isort absent. Pre-commit hook absent. `pytest-cov` is a
dev dep but coverage is never measured.

**Fix (one PR, ~1 h)**:

1. `.github/workflows/ci.yml` — Python 3.9, 3.11, 3.12 matrix; `pip
   install -e .[dev]`; run `pytest -q` + `mypy engine algorithms agents
   games cli`. Fail the job on either.
2. Add **ruff** (`ruff>=0.5`) to `[project.optional-dependencies].dev`
   with a minimal `[tool.ruff]` in `pyproject.toml`: line-length=100,
   target-py=3.9, select `E,F,I,W,UP,B` (imports, unused, bugbear,
   pyupgrade). Don't add formatter yet — codebase is consistent.
3. `.pre-commit-config.yaml` with `ruff`, `ruff-format`,
   `check-yaml`, `end-of-file-fixer`. Optional — CI is enough for v1.
4. Add coverage gate: `pytest --cov=engine --cov=algorithms
   --cov=agents --cov=games --cov-report=term --cov-fail-under=80`.
5. Fix the legacy build backend (`setuptools.backends._legacy:_Backend`
   in `pyproject.toml` — that's an undocumented private path in
   setuptools; any future setuptools upgrade could silently break the
   package build). Migrate to the canonical
   `build-backend = "setuptools.build_meta"`.

**Blocker**: §5 T1–T3 must land first so the initial `mypy` run
is green.

**Effort**: 1 h for CI + ruff config; +30 min to adopt the modern
build backend + validate `pip install -e .` still works.

---

## 7. Configuration & reproducibility (P2)

The codebase takes seeds seriously inside each subsystem (every
`MCTSSearch`, `ChanceSampling`, `Environment._chance_rng`), but the
*composition* is fragile:

- `Environment(chance_seed=None)` → non-deterministic chance. Tournament
  scripts are expected to always set a seed, but nothing enforces it.
- `cli/*.py` argparse `--seed` defaults vary: `None` in `run_tournament.py`,
  `random.randint(...)` in `play_game.py`, explicit `0` elsewhere.
- `engine/config_registry.py` (184 lines) manages named experiment
  configs but is coupled to YAML file I/O and disk layout — the tests
  hit the filesystem.

**Fix (two commits)**:

1. Add `strict_reproducible: bool = False` kwarg to `Environment`. When
   `True` and `game.game_type & GameType.STOCHASTIC` is non-zero, require
   `chance_seed is not None`. Tournament / benchmark CLIs set
   `strict_reproducible=True` by default.
2. Typed config layer for experiments: replace the JSON-passing + file
   I/O in `engine/config_registry.py` with a `dataclass`-backed
   `ExperimentConfig` (pydantic optional). Keep the JSON round-trip for
   external tools but route all *internal* callers through the dataclass.
   Put the file-I/O behind an interface so tests can stub it.

**Effort**: 30 min for (1); 2 h for (2). Big readability payoff; low
risk because (2) is an internal refactor, not an API change.

---

## 8. Further modularisation (P2)

Carried over from old §§2 / 10, still applicable but now less urgent.

### 8-A. `engine/game.py` — 470 lines, still growing

Session 5 added three default methods (`heuristic_fast`, `move_ordering`,
`bucket_outcomes` helper). Every future hook lengthens the same file.

**Fix**: subpackage `engine/game/`:

- `engine/game/types.py` — `GameType` flag enum, `State`/`Action` TypeVars.
- `engine/game/abc.py` — the abstract `Game` class + abstract methods only.
- `engine/game/defaults.py` — the default implementations of
  non-abstract hooks (`heuristic_fast`, `move_ordering`,
  `chance_outcomes_bucketed` fallback, `state_key`, `legal_actions_rollout`,
  …) as mixins on `Game`.
- `engine/game/buckets.py` — the `bucket_outcomes` helper.
- `engine/game.py` — thin re-export barrel (`from engine.game.abc import
  Game` etc.) for backwards compatibility.

**Effort**: 2.5 h + import-update grep pass. **Blocker**: §5 T4 (type
propagation) is easier to do *before* this split, not after.

### 8-B. Per-game megamodules

Current sizes (lines):

| Game | `state.py` | `game.py` | `evaluation.py` |
|---|---|---|---|
| Odin | 480 | 486 | 105 |
| Kingdomino | 405 | 394 | 71 |
| Schotten Totten | 351 | 327 | **489** |

Schotten Totten's `evaluation.py` is the biggest file in the repo. Odin
`state.py` + `game.py` together are ~1 000 lines. Each mixes
low-level mutation, legality, scoring helpers, undo bookkeeping, and —
for ST — 10 heuristic components.

**Fix** (incremental, when touching each game anyway):

- `games/schotten_totten/evaluation/` → `components.py` (per-term
  functions), `weights.py` (the `DEFAULT_WEIGHTS` dict + GA provenance
  comment), `aggregate.py` (the weighted-sum entry point). Purely
  mechanical extraction, no behaviour change.
- Kingdomino: peel `placement.py` and `draft.py` out of `state.py` +
  `game.py`. Currently placement logic is ~180 lines inside `state.py`.
- Odin: peel `trick_resolution.py` and `action_encoding.py` out of
  `game.py`. Cards / valid-plays already live in their own module.

**Effort**: 2 h per game. **Not urgent** — the games aren't changing
often. Do when a game file crosses 600 lines.

### 8-C. `experiments/` — tournament vs benchmark responsibilities

`experiments/tournament.py` (178 lines) owns sequential + parallel
match loops, PIMC wrapping, and aggregation. `experiments/benchmark.py`
overlaps with "run many games, collect stats". The parallel path lives
in `engine/parallel.py` with a different task type.

**Fix**: extract `experiments/match_runner.py` with one function:

```python
def run_match(
    game: Game,
    agents: Sequence[Agent],
    *,
    seed: Optional[int] = None,
    pimc_worlds: int = 1,
) -> MatchResult:
    """Single-match executor shared by Tournament, Benchmark and parallel runner."""
```

`Tournament` and `Benchmark` then only *schedule* matchups and
aggregate; PIMC wrapping lives in `run_match`. Parallel runner calls
`run_match` through its picklable factory too — the three code paths
that wrap agents with `wrap_if_imperfect(…)` collapse to one.

**Effort**: 1.5 h. Clarifies test boundaries (easier to fake a match
run in tests).

### 8-D. `interface/` — route handlers per resource

`interface/server.py` (286 lines) + `game_session.py` (344 lines) +
`game_manager.py` bundle HTTP routing, WebSocket protocol, and session
lifecycle. Growth will compound.

**Fix** (only when shell gains features): split `server.py` into
`routes/session_routes.py`, `routes/registry_routes.py`, and keep
`server.py` as the FastAPI app factory. Defer until a second HTTP
resource joins "session".

### 8-E. `llm/` — per-game serializer protocol

`llm/state_serialization.py` currently assumes Schotten Totten. Any
second LLM-playable game will duplicate the adapter pattern.

**Fix**: mirror `interface/view_adapter.py` — an `LLMStateAdapter`
Protocol registered next to `interface/registry.py::GameSpec`.
Defer until a second LLM game exists.

---

## 9. Performance — deferred wins (P3)

These were flagged by the session-3 profiler and remain true; they are
**not** blocking anything, but the day MCTS gets a 2× budget bump they
will dominate again.

| # | Location | Observation | Fix direction |
|---|---|---|---|
| P1 | `games/kingdomino/state.py::Board.state_key` | Sorts the board dict on every call. MCTS with tree reuse hits this ~15 k times per decision. | Add `Board._key_cache: Optional[tuple]` invalidated by `_invalidate_spatial_caches()`. Piggybacks on existing dirty-flag infrastructure. |
| P2 | `games/odin/cards.py::_valid_plays_cached` | Inner `sorted(hand_key)` on cache miss. Session-4 brought hit rate to 83 %, but the miss path is still hot. | Precompute `sorted(tuple(hand))` once at `apply_action` / `undo_action` time on `OdinState`; pass into the cache as the key. |
| P3 | `games/odin/state.py` undo via `rng.getstate()` | Structural: every undoable chance-affecting action snapshots RNG. Known cost, deferred behind a "future redesign" note in `PROFILER.md`. | Explicit deck-stack with undo-stack of drawn indices; no RNG snapshot required. Large effort; only if Odin search needs another 2×. |
| P4 | Kingdomino MCTS rollout dominated by `_can_place_fast` | `PROFILER.md` **MCTS-KD-ROLLOUT**. | Bitmask-based neighbour check; medium effort / medium gain. |
| P5 | `games/schotten_totten/evaluation.py::evaluate` — 10 components, re-computed per leaf | Composite fitness recomputes per-frontier stats from scratch each call. | A single incremental `_FrontierStats` cached on the state (invalidated by PLAY / CLAIM) would amortise across AlphaBeta siblings. Needs care (cache invariance) — 4 h. |

All P3. Only touch when profiling demands it.

---

## 10. Test coverage & fuzz (P2)

Session 5 added `tests/test_chance_bucketing.py` (14 contract tests).
Coverage is now 320 passing / 1 skipped in ~2.5 s — very good for a
codebase of this size, but still **example-based**, and a few hot paths
have no dedicated test file.

New tests worth having:

| Test file | Purpose |
|---|---|
| `tests/test_sparse_sampling.py` | `ChanceSampling(max_samples=K)` converges to the exact expectation as `K → n`; chi-square check that `subsample()` marginals match weights. |
| `tests/test_mcts_tree_reuse.py` | `MCTSAgent(reuse_tree=True)` gives the same action as `reuse_tree=False` for equal seeds on a perfect-info game (Kingdomino); `_state_index` hit-rate > 0 after 2 moves. |
| `tests/test_mcts_truncation.py` | `MCTSSearch(rollout_truncation_depth=K)` reward ∈ `[0, 1]`; `-1` sentinel picks up `Game.recommended_mcts_truncation()`; `0` plays to terminal. |
| `tests/test_weighted_chance_sampling.py` | `sample_chance_child` with non-uniform probs draws proportional to weights (χ² over 10 000 draws). |
| `tests/test_state_key.py` | Per game: same-state-different-apply-order → same key; any public field change → different key; ABC default returns `None`. |
| `tests/test_errors.py` | Every typed error from §2 is raised where expected. |
| `tests/test_star1_with_sampling.py` | C5. |

Property tests (hypothesis) — optional but prod-grade:

| Test file | Strategy |
|---|---|
| `tests/test_apply_undo_roundtrip.py` | `hypothesis.strategies` for each game's action space; assert `apply → undo` restores `state_key(state)` byte-equal. |
| `tests/test_legal_actions_subset.py` | `legal_actions(state) ⊆ range(num_distinct_actions)` for any reachable state. Cheap invariant, massive safety net if `action_to_int` ever drifts. |

**Effort**: 6 h for the unit tests + 4 h for the first hypothesis
suite against Kingdomino (smallest action space, easiest strategies).

---

## 11. Docs, onboarding & release hygiene (P2)

Git repo is initialised (`.git` / `.gitignore` present), but:

- **No `CHANGELOG.md`**. Every commit message is load-bearing. Adopt
  Keep-a-Changelog; retroactively record sessions 1–5 as entries.
- **No `CONTRIBUTING.md`**. Contribution conventions (how to add a
  game, how to register a view adapter, which tests must pass) live
  inside `ARCHITECTURE.md` and `INTERFACE.md` but are not promoted.
  Move them out; cross-link.
- **`IMPLEMENTATION.md` drift** from actual behaviour (search +
  `heuristic_fast` auto-select) — see old §9-I. Either update it or
  rename it to `IMPLEMENTATION_HISTORY.md`.
- **`requirements.txt` vs `pyproject.toml` drift**: `requirements.txt`
  lists only numpy + pytest; `pyproject.toml` is the source of truth.
  Delete `requirements.txt` or regenerate it from
  `pyproject.toml` in CI.
- **No `CODEOWNERS`**, no issue / PR templates. Add minimal ones for
  GitHub once there's a second contributor.

**Effort**: 2 h for the three Markdown files; 30 min for the
requirements deduplication.

---

## 12. Sequenced plan (rough hour budget)

Ordered by **ratio of payoff to effort & risk**. All
P1 items should land before any new feature.

| # | Item | Deps | Effort | Priority |
|---|---|---|---|---|
| 1 | §1 Correctness asserts (C1–C7) + §2 Error hierarchy | — | 5 h | P1 |
| 2 | §3 Logging shim + CLI adoption | §2 | 2.5 h | P1 |
| 3 | §5 T1–T3 (remove `# type: ignore`) | — | 1 h | P1 |
| 4 | §6 CI + ruff + modern build backend | 1, 2, 3 | 1.5 h | P1 |
| 5 | §11 CHANGELOG / CONTRIBUTING / requirements cleanup | 4 | 2 h | P1 |
| 6 | §4 Agent observability API (MCTS/AlphaBeta stats) | 2 | 1.5 h | P2 |
| 7 | §5 T4–T6 (propagate `Game[State, Action]` generics; strict mypy) | 6 | 3.5 h | P2 |
| 8 | §10 missing unit tests (C3, C5, tree reuse, errors, state_key, weighted sampling, sparse sampling, truncation) | 1, 2 | 6 h | P2 |
| 9 | §7 strict_reproducible + typed experiment config | — | 2.5 h | P2 |
| 10 | §8-A `engine/game/` subpackage split | 7 | 2.5 h | P2 |
| 11 | §8-C `experiments/match_runner.py` extraction | 2 | 1.5 h | P2 |
| 12 | §10 hypothesis suite (KD apply/undo roundtrip) | 4 | 4 h | P3 |
| 13 | §8-B per-game megamodules (each game on demand) | — | 2 h each | P3 |
| 14 | §8-D / §8-E shell / LLM adapters (trigger-driven) | product | — | P3 |
| 15 | §9 profiler follow-ups (P1–P5) | profile push | — | P3 |

**P1 bundle** (items 1–5) is ~12 hours of focused work and moves the
codebase to "there is no silent failure, no drift between docs and
code, and CI catches regressions".

**P2 bundle** (items 6–11) is another ~17 hours and is the content of
an ordinary sprint; it closes out typing, observability, test gaps, and
the largest modularisation debts.

**P3** is optional and growth-triggered.

---

## 0. Completed register — sessions 1–5

Historical record of what *was* fixed in session 5 (closing out the
previous iteration of this file). Left here so future reviewers don't
re-open landed issues.

### Magic numbers (done)

- **M1, M2, M5** — `UCB_EXPLORATION_DEFAULT`, `MCTS_ROLLOUT_SAFETY_CAP`,
  `STAR1_PROB_EPS` → `algorithms/constants.py`.
- **M3** — `heuristic_to_reward(h)` helper in `algorithms/constants.py`.
- **M7** — `ALPHABETA_DEFAULT_DEPTH` / `ALPHABETA_DEPTH_BY_GAME` in
  `algorithms/constants.py`; `default_alphabeta_depth()` in
  `agents/tree_search_agent.py` accepts game / key / name.
- **M8** — `MCTS_TRUNCATION_DEFAULT` shared between Kingdomino and
  Odin (via `algorithms/constants.py`).
- **M11, M12** — `INTERACTIVE` / `TOURNAMENT` / `GA_OPPONENT`
  `AgentProfile`s in `agents/defaults.py` carry iteration budgets and
  PIMC K together.

### Modularisation (done)

- **M-B** — `SearchContext` dataclass threaded through
  `algorithms/minimax/search.py`; eliminated the four-way positional-arg
  smell.
- **M-C** — `algorithms/mcts/search.py` split into
  `node.py` / `chance.py` / `rollout.py` / `search.py`.
- **M-D** — `bucket_outcomes` helper in `engine/game.py`; each game's
  override is now a one-liner.
- **M-E** — `agents/defaults.py` (`make_mcts`, `make_alphabeta`,
  `make_heuristic`, `make_random`, `create_agent`).
- **M-F** — `games/registry.py` is the single source of truth;
  `engine/parallel.py`, every `cli/*.py`, and `interface/registry.py`
  route through it.
- **M-G** — `cli/argparse_common.py` (shared `--game`, `--seed`,
  `--agents`, `--parallel` flags).

### Naming / API cleanup (done)

- **N1** — `ChanceSampling.sparse` → `should_sample` (alias retained).
- **N2** — `ChanceSampling.sample` → `subsample` (alias retained).
- **N3** — `MCTSSearch._key_fn` removed; callers use `game.state_key`
  directly.
- **N5** — `MCTSNode.chance_probs` is a non-Optional `Dict`.
- **§8 getattr sprawl** — Game ABC now provides defaults for
  `heuristic_fast`, `move_ordering`, `chance_outcomes_bucketed`,
  `state_key`, `legal_actions_rollout`, `default_rollout_policy`,
  `recommended_mcts_truncation`. Searches call hooks directly; no more
  `getattr` / `hasattr` probing.

### Dead code (done)

- **D1–D4** — unused imports removed from
  `games/odin/evaluation.py` and `algorithms/minimax/search.py`.
- **D5** — `cli/tune_heuristic.py` now builds its MCTS opponent via
  `make_mcts(game, profile=GA_OPPONENT)`, so the session-4
  `rollout_truncation_depth=-1` / `reuse_tree=True` flags are applied
  consistently.

### Tests added (done)

- `tests/test_chance_bucketing.py` — 14 contract tests for
  `bucket_outcomes` + each game's `chance_outcomes_bucketed`.
- Baseline increased from **306 passed + 1 skipped** to
  **320 passed + 1 skipped**, runtime 2.4 s → 2.5 s.

### Items still open from the old register

All moved into the forward plan above:

- **M-A** negamax unification → still open (one of the few
  modularisation items skipped because the three-walker symmetry is
  deliberate). Track as §8 optional.
- **M-H / M-I / M-J / M-K / M-L** → §8-A / §8-B / §8-C / §8-D / §8-E.
- **C1–C5** → §1.
- **N4** (`rollout_truncation_depth=-1` sentinel) → §5 T1–T3 cleanup.
- **N6 / N7** (free-function vs method; weighted-pick unification) →
  absorbed by M-B / M-C; no further work.
- **P1–P4** profiler items → §9.
- **9-A / 9-B / 9-C / 9-D / 9-F / 9-G / 9-H / 9-J / 9-K** → retired
  (9-A via M12, 9-E via ABC defaults, 9-H via `algorithms/constants.py`
  and `agents/defaults.py`, 9-K via `games/registry.py`).

---

*Last updated: April 2026, post-session-5. Next review trigger: P1
bundle lands, or a fourth game is added, whichever comes first.*
