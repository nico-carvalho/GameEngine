# Codebase cleanup — 1 October 2026

The cleanup follows a structural scan and focused review of packaging, CI,
factories, CLI execution, mutable search, rollouts, replay, LLM parsing, sessions
and game caches. The findings and dispositions are recorded below. Source
cleanup and expanded checks are implemented; native browser acceptance and the
remote platform matrix remain separate release gates. No commit or push was made.

## Changes and confirmed defects

| Finding | Result |
|---|---|
| C01: clean npm installation | Stop ignoring the lockfile; configure Node 22 in CI. Fresh locked installation and 52 renderer tests pass. |
| C02–C04: seats and seeds | Preserve duplicate seats with numbered labels. Resolve omitted master seeds once. Seed CLI agents, chance events and wrappers; share signature-bound factory calls that do not swallow constructor errors. Seed self-play collection and replay sampling. |
| C05: LLM replies | Accept only a complete legal action number, optionally bracketed. Reject unrelated numbers, retry and use an owned seeded fallback. Viewer-aware public serialization uses observations. |
| C06: excluded static debt | Ruff now includes experiments. All 230 runtime Python files pass Mypy, including CLI, Strategy, UI, RL, LLM and visualization. Remove all owned-package type overrides. Optional provider/Torch/Uvicorn imports have dependency-specific missing-stub exceptions. |
| C07: unused private functions | Remove nine verified unused helpers, listed below. Preserve registered routes, extension hooks and useful public utilities. |
| C08: replay duplication | The legacy transition buffer delegates FIFO storage and uniform sampling to the shared generic buffer. Keep its transition object, default capacity and readiness threshold; add seeded sampling and explicit invalid-input rejection. Prioritized replay remains a separate algorithm. |
| C09: catalog scaffolding | Replace constant status properties with descriptor fields. Honor `include_deprecated` and filter categories using those fields. Preserve existing keys, flags and compatibility categories. |
| C10: numeric ownership | Name Solitaire priority tiers and the progress threshold. Share the 25 ms UI search budget and AlphaBeta depth recommendations. Keep rule data, tuned weights, tolerance meanings and test expectations in their owning modules. |
| C11: rollout cap claim | Correct the claim that every rollout reaches terminal. Measure a bounded reachable-state sample; retain the 200-ply cap and existing neutral fallback. |
| C12: complex analysis | Split strategy maps into observed, causal and comparison calculations. Consolidate stratum means, remove duplicate validation and annotate the statistical boundaries. Preserve public analysis entry points and output. |
| C13: browser acceptance | Existing reconnect/privacy checks remain passing. Native download, print preview and narrow-screen acceptance remain unverified because the available embedded browser did not support those checks. |
| C14: metadata/docs | Align npm with the existing Python MIT declaration, add LICENSE, remove the nonexistent npm entry point, fix archived-document references and update CMD recipes. |
| C15: Windows result printing, discovered during cleanup | All six games completed but then raised `UnicodeEncodeError` on a star in redirected CP1252 output. Use an ASCII top-reward marker; a regression and actual six-game CLI runs pass. |
| C16: dedicated checkpoint scoring, discovered during cleanup | Public catalog cleanup had stranded `rl` and `heuristic_tuned` callers. Construct the pure checkpoint agent and tuned opponent through dedicated factories. Preserve the public catalog. Support direct `.pt` lineage checks and print gates lacking numeric fields. Non-tiny profiles may provide profile evidence; dataset independence and all other hard gates still apply. |
| C17: confidence interpretation, discovered during cleanup | The Wilson helper treated every confidence other than 95% as 99%. Compute the requested normal quantile, validate counts/confidence and preserve historical rounded 95%/99% results. |
| C18: linear learner import, discovered during cleanup | Re-export the shared feature schema; the linear Q-learning package previously failed to import `FEATURE_NAMES`. A real seeded training regression passes. |

Ruff also removes unused imports and normalizes included experiment code. Those
mechanical edits do not represent new algorithmic optimizations.

## Removed helpers and retained boundaries

Reference checks covered runtime code, tests and string registrations before
removal. These private functions had no callers and duplicated an active path
or belonged to a replaced implementation:

| File | Removed function |
|---|---|
| `games/four_in_a_row/state.py` | `_drop_row`, `_column_cache_is_consistent` |
| `games/four_in_a_row/evaluation.py` | `_is_playable_empty` |
| `games/checkers/game.py` | `_inside` |
| `games/kingdomino/board.py` | `_can_place_fast` |
| `games/kingdomino/state.py` | `_apply_draw_tile` |
| `games/solitaire/game.py` | `_is_valid_tableau_sequence` |
| `rl/four_in_a_row_cnn.py` | `_raw_search_example_hash` |
| `cli/tune_heuristic.py` | `_evaluate_config` |

The zero-name-reference scan was triaged, rather than treated as a deletion
list. Registered FastAPI handlers are called by the router. Game redaction,
network training methods and the action-space property implement public
contracts. Public encoding/card/board/claim helpers, orientation-cache reset,
batched execution, match summaries and statistical summaries remain useful
direct APIs. MCTS node/chance inspection helpers remain available for custom
search callers. Provider factories and prompt/action formatting remain public
optional integrations. `make_rl`, `make_tuned_leaf_rewards`, `score_fast` and
`create_mlp_network` remain supported programmatic construction/evaluation APIs;
they are not extra browser choices. The LLM serializer's privacy contract was
corrected before retaining it. No public API was removed merely for lacking an
internal caller.

Compatibility changes are deliberate: empty replay capacities, nonpositive
sample sizes and invalid readiness thresholds now raise early; LLM free-form
responses no longer guess an action from surrounding digits. Historical
experiment files and serialized transition/strategy payload formats are retained.

## Behavior and optimization evidence

The comparison loads the pre-cleanup source from the preserved snapshot and
uses frozen inputs. On **242 reachable Solitaire states** from twelve seeded
deals, **1,096 action priorities**, legal/rollout action lists and **three seeded
rollout choices per state** match. The requested **29 September dashboard's
computed analysis payload is identical** before and after the refactor; the
comparison uses a copied database.

A diagnostic sample runs 31 rollouts at each of two horizons. With the 200-ply
cap and no truncation, all 31 reach terminal and none hit the cap. At truncation
8, three reach terminal and 28 truncate; none hit the cap. These prepared states
are a limited sample, not an independent strength experiment or proof that
every deal finishes within the cap. There is no evidence here to change the
cap or leaf reward. Losses and cutoffs do not establish unsolvability.

Search review retains existing reference comparisons and counterexamples for
chance bounds, transposition tags/keys, canonical actions, deadline restoration,
hidden-world invariance, cache invalidation, terminal/truncated learning targets,
dataset partitions, session ownership and asynchronous cancellation. The full
rule/search/privacy regressions remain the engineering gates. This review does
not prove every rule branch or establish new Odin, Solitaire or Kingdomino
playing strength. No evaluator weights, budgets or game rules were retuned.

Large rule/search modules and `_claims`/tuner orchestration remain together
where extraction would only move code without reducing repeated reasoning.
Future Odin multiplayer/budget experiments, Solitaire strength/solvability
research and Kingdomino two-king/draft-policy improvements remain separate
work in [the roadmap](../../IMPROVE.md).

## Validation and commit preparation

Final validation is **892 passed / 13 skipped / 88.61% core coverage**, plus
**52 JavaScript tests**. Details are recorded in [VALIDATION](../VALIDATION.md). Local Python is
3.12.13 with CPU Torch; Node is 22.14.0. The expanded typing check also passes
in a fresh dev-only check without Torch or Uvicorn installed. A separate fresh base
installation contains NumPy and the project, without FastAPI or Torch, and
completes a game. An installed wheel outside the checkout passes six-game
payloads, routes/assets and bundled/local/custom configuration precedence.

All **23 public CLI main paths** were exercised with bounded work in scratch
directories, in addition to their help/import checks. This includes actual
training, evaluation, checkpoint scoring, isolated heuristic promotion and
server HTTP routes. These runs do not promote any working-checkout weights or
use its leaderboard. A tiny trained checkpoint's scoring run completes and
reports failed promotion gates as expected.

The pre-cleanup snapshot preserves **383 files / 2,723,078 bytes**, plus original
Git status. At the implementation checkpoint, cleanup changed 104 existing
files and added seven, with no recorded configuration changes or whole-file
deletions. The subsequent documentation cleanup is recorded below.
`tools/prepare_source_export.py` exports tracked and nonignored
untracked regular files without staging, requires the original Git checkout,
refuses existing output directories and writes a hash manifest. It excludes
ignored generated runtime data. The durable candidate file list is
[`cleanup-commit-files-2026-10-01.txt`](cleanup-commit-files-2026-10-01.txt); its
381 files at that checkpoint include previously untracked Checkers,
Strategy, bundled defaults, UI assets and regressions required by imports.
Tracked deletions are captured separately. No candidate file exceeds 1 MiB,
and common credential-pattern checks have no matches. This is a preparation
audit, not a guarantee that arbitrary secrets can never appear in text.

The 29 September dashboard, archived dashboards, promoted configurations,
leaderboard and historical experiments remain intact. They are local runtime
data and are not required for a clean source checkout to import or package.

Remaining release gates: native browser download/print/narrow-screen acceptance,
and the remote Python 3.11/3.12/3.13 plus operating-system CI matrix. A local
Windows Python 3.12 run does not certify those platforms.

Local evidence: `.codex_tmp/cleanup-20261001/` contains source manifests, full
test/coverage logs, expanded type checks, clean install/npm logs, equivalence
results and CLI logs. Private diagnostic fixtures stay ignored. The durable
results and limitations are recorded here so the commit does not depend on
local logs.

## Documentation and ignore rules

A subsequent documentation pass compared the README with the `dev` branch's
committed overview. It retains the project name and core features, updates the
six-game list and install/test commands, and sends detailed workflows to their
owning guides. The documentation index links directly to current guides and
dated evidence.

Nine obsolete or redundant Markdown files were removed: the root
`CODEBASE_REVIEW.md`, `REMEDIATION_PLAN.md` and `TRACK.md` pointers; the completed
`docs/CODEBASE_CLEANUP_PLAN.md` and `docs/PERFORMANCE_PLAN.md`; the archived
`IMPLEMENTATION.md`, `PLAN.md` and `RULES.md`; and the archived README snapshot.
Reviews, measured experiments, rejected optimizations and teaching material
remain available. Removed text is preserved in an ignored local backup at
`.codex_tmp/documentation-cleanup-20261001/before/`.

Ignore rules cover local credentials, environments, caches, builds, test
reports and generated runtime data. The npm lockfile, UI assets, bundled
defaults and existing versioned configuration snapshots remain commit
candidates. The candidate file list is refreshed after these removals; Git
records four tracked Markdown deletions separately.

Verification covers 159 local links across 34 retained Markdown files and 70
ignore-rule cases, with no tracked file unexpectedly ignored. The README's
scoring example completes four clean games from the candidate source export;
the wheel builds with the current README, MIT license, assets and defaults.
Comment/docstring references to retained profiler/refactor records now use
their archive paths; executable syntax is unchanged. Ruff, formatting and Git
whitespace checks pass. The full-suite results above remain the implementation
checkpoint, and the browser/platform gates remain open.

## Pre-push follow-up — 19 October 2026

At the owner's request, the project LICENSE and Python MIT declaration were
removed, and the private npm package is marked UNLICENSED. Dependency licenses
are retained. The README now follows the GitHub overview/install/commands style
in 68 lines. The current candidate list has 380 existing files. CI includes
the active dev branch. The locked source-map-js and undici dependencies were
updated within their supported ranges after npm reported two high-severity
packages; a fresh install reports zero known vulnerabilities and all 52
JavaScript tests pass. Current verification is recorded in VALIDATION.md.
