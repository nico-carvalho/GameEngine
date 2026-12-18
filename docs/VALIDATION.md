# Validation and release checks

## Three independent test levels

Use the [test map](../tests/README.md) to select a domain or marker.

| Level | Setup | Run |
|---|---|---|
| Python rules, agents, sessions and FastAPI sockets | Python 3.11+ with `python -m pip install -e ".[dev]"` | `python -m pytest -q -rs` |
| JavaScript client with jsdom | [Supported Node version](../package.json) such as 22.13+ in the 22.x series and `npm ci` | `npm run check:js` and `npm test` |
| Browser against Uvicorn | Python with `python -m pip install -e ".[web]"`, the same Node setup, then `npx playwright install chromium` | `npm run test:e2e` |

The Node tests run offline after setup, without Python or a browser. The
[shared examples](../tests/fixtures/websocket-v1.json) contain stable public
fields from real messages. Python checks the server against these projections.
Node exercises them with the client. Keep dynamic IDs and tokens out of fixtures.

Playwright starts the real application on a system-assigned loopback port
with temporary data, then closes it on worker shutdown. Set `PYTHON` to the
interpreter path if the active shell resolves `python` to another environment.
For an existing Edge installation, use `$env:E2E_CHANNEL="msedge"` in PowerShell
instead of downloading Chromium. Linux CI installs Chromium with its OS dependencies.

Run `npm run test:e2e -- --grep=p0` for all boards, a complete match, undo,
reconnect and spectator ownership. The full command adds the AI turn,
composed actions in the other games and a fresh Atlas campaign. Its chart
libraries are disabled to exercise the offline fallback. Test remote Vega
rendering and native print separately. The three jobs run independently in CI.
Failure evidence includes synthetic-board screenshots and selected event
fields in `artifacts/e2e/`. Traces are disabled to keep credentials private.

For a negative control in a disposable copy, remove the `revision` field
from `GameSession.full_state_message` and run
`npm run test:e2e -- --grep=undoes`. The first click should leave the
display at turn zero and fail the test. Restore the field in that copy and
rerun. Never remove the field from a live session.

## Tournament and profile checks on 17 December 2026

The Windows Python 3.12 run preserved all 1,548 previous pytest IDs and
outcomes. The 37 new cases passed, bringing the total to 1,569 passes
and 16 unchanged chance-node skips. Core coverage reached 92.09%.
Ruff and mypy passed, along with 64 Node tests, 12 headless Edge scenarios,
16 CPU Torch course checks and the 10,000-board Checkers codec test.
All 448 saved settings matched and the five-seed probe returned 560 legal
first and repeat moves across all 56 game and model pairs. Each pair also
produced a legal opening move with the browser playing budget and seed 19.
The installed wheel passed its smoke test and the strict two-worker check.

Random agents produced identical action sequences and rewards in sequential
and two-worker tournaments for all seven games. This check used seed 1 for
both Klondike variants and seed 19 elsewhere. The [batch tests](../tests/experiments/test_match_runner.py)
also exercise factories that change sampling budgets between deals.

For a long-game check, run one random entrant with seed 19 and the default
four worlds in each Klondike tournament. Both reached 1,000 moves and were
excluded from scoring. In a separate timed run, rebuilding the sampled
[repetition history](../games/solitaire/state.py) accounted for about 93%
of elapsed time in each game. This measurement is specific to these deals.

To reproduce the [worker error check](../tests/experiments/test_tournament_streams.py),
run `gt-tournament --game four_in_a_row --agents random random --games 1 --max-turns 1 --seed 19 --parallel --workers 2`.
Expect a prompt nonzero exit with `MaxTurnsExceeded`. Adding `--lenient`
completes the run without an eligible Elo result. The [Atlas checks](../tests/strategy/test_campaigns.py)
compare pooled visits with the original profile-specific observations.

## Pre-commit corrections on 16 December 2026

The Windows run with Python 3.12 and CPU Torch retained the 1,517 preceding
pytest IDs and outcomes, including the same 16 chance-node skips. All 31 new
cases passed. The full run had 1,532 passes and 92.03% core coverage.
Ruff passed lint and formatting, and mypy checked 284 files. All 64 Node
tests, 12 headless Edge scenarios and 16 standalone RL checks passed.
The installed wheel, both Checkers viewport checks and the 10,000-board
codec stress test passed.

All 448 settings matched the pre-correction snapshot. The five-seed
[timing probe](OPTIMIZATIONS.md#repeatable-checks) returned 560 legal
first and repeat moves across 56 game and model pairs. This checks legality
under load. Compare latency separately on an idle machine.

The [registry tests](../tests/rl/test_runtime_registry.py) cover callable
factories, derived games and rule-specific deduplication. Recheck
[seat rotation and cancellation](../tests/experiments/test_arena.py),
[worker budgets](../tests/experiments/test_tournament_streams.py),
[capped profiles](../tests/experiments/test_profile_search_agents.py)
and [Atlas budget aliases](../tests/strategy/test_atlas_confirmation.py)
when changing profile resolution.

## Phases 9–12 regression checks

```bash
python -m pytest -q tests/contracts/test_play_profiles.py tests/experiments/test_arena.py tests/experiments/test_tournament_factories.py tests/experiments/test_tournament_streams.py
python -m pytest -q tests/rl/test_dataset_publication.py tests/rl/test_runtime_registry.py tests/contracts/test_optimization_baseline.py
python -m cli.run_arena --game four_in_a_row --agents heuristic random --games 1 --seed 19
```

The [playing contract](../tests/contracts/test_play_profiles.py) compares
all 56 game and agent pairs with live session settings. The historical
[optimization contract](OPTIMIZATIONS.md#repeatable-checks) retains the
original 392 hashes. Check the current 448 configurations separately.
Compare the same recording fields and budgets. Timed decisions may vary.

On Windows, all 56 pairs returned a legal first move without changing the
initial position, ordered legal actions or actor observation. The arena ran
all seven game keys. Sequential tournaments ran two games per key. On
Four in a Row each public computer agent played Random through the arena
and a two-worker tournament, for eight and sixteen games respectively.
A scripted human also played a complete game against Heuristic through
each CLI. The tournament smoke checks ran in disposable log directories.

Training one epoch with seed 19 reproduced all ten CNN and eight MLP
weight tensors on the same small CPU datasets. Prior checkpoints chose
the same legal moves as the new checkpoints. An isolated wheel with
local dependencies ran the arena entry point and validated data without
Torch.

The 16 December 2026 Windows run retained all 1,432 phase 8 test IDs
and outcomes. The 85 additional tests passed.

| Check | Result |
|---|---|
| Python 3.12 with CPU Torch | 1,501 passed and 16 unchanged chance-node skips |
| Core coverage | 8,693 of 9,452 statements (91.97%) |
| Static analysis | Ruff lint and formatting passed. mypy checked 284 files. |
| JavaScript | Syntax checked in 34 files and all 64 Node tests passed |
| Browser | All 12 Playwright scenarios passed on headless Edge |

Keep turn caps separate from rules-based endings. For example, Random
versus Random at seed 2 reached the 1,000-turn limit on both Klondike
variants. The [arena regression](../tests/experiments/test_arena.py)
exercises that path with a short limit. Repetitions remain valid endings.

## Phases 6–8 regression checks

```bash
python -m pytest -q tests/games/solitaire tests/contracts/test_solitaire_variants.py tests/contracts/test_state_isolation.py
python -m pytest -q tests/rl tests/cli/test_checkpoint_scoring.py
python -m pytest -q tests/algorithms tests/agents tests/contracts/test_optimization_baseline.py
```

[Runtime tests](../tests/rl/test_runtime_registry.py) exercise a collection-only
game with a dynamically registered trainer, data validation with Torch imports
blocked, and checkpoint reloads on CPU. The [wheel smoke test](../tests/wheel_smoke.py)
also validates a dataset through the installed registry without training.

The Windows run with Python 3.12 and CPU Torch retained all 1,408 phase 5
test IDs and outcomes. The 24 new cases passed. In total 1,416 passed and
16 chance tests skipped because their games have no reachable chance node
in the tested openings. Coverage of engine, games, agents and algorithms
was 91.79%. Node passed 64 tests and Playwright passed 12 with Edge.

One seeded CPU epoch per learner gave the same weight digests as the phase 5
implementations on the same small datasets. Old and new checkpoints chose
the same legal actions on fixed observations. See [performance checks](OPTIMIZATIONS.md#follow-up-checks)
for the separate deterministic and timing comparisons.

## Phase 3 registry and contract checks

Run the [registry tests](../tests/contracts/test_registries.py) when adding a
game or model. They exercise every supported player count and check the
browser, Atlas and supervised training selections against the core game
specifications. The [profile tests](../tests/contracts/test_profile_requests.py)
reconstruct the requested settings and independent seed streams in a fresh
interpreter. The [import checks](../tests/contracts/test_layer_imports.py)
compare direct imports and literal dynamic imports to the known exceptions.

```bash
python -m pytest -q tests/contracts tests/algorithms/test_generic_search_baseline.py
python -m pytest -q tests/strategy/test_row_contracts.py tests/rl/test_schema_compatibility.py tests/rl/test_data_boundaries.py
```

The Windows run with Python 3.12 and CPU Torch retained the 1,203 phase 2
IDs and their outcomes. All 200 additional cases passed. Core coverage was
8,479 of 9,272 statements (91.45%). The 392 configuration records matched
the reference archive byte for byte. Timed searches can still choose
different moves under load. See [measurements](OPTIMIZATIONS.md).

## Phase 2 migration checks on Windows

The move from 68 Python test modules to 117 preserved all 1,202 collected
IDs after mapping module paths, including classes and parameter suffixes.
The same 1,186 passed and the same 16 chance cases skipped with identical
reasons. All 45 cases in the previous CPU selection remain in its 104 cases.
The standalone course command also ran 16 checks. Two stale examples now use
the initial Four-in-a-Row observation and legal mask.

The first coverage comparison found four lines that depended on the positions
reached during the run. A [legal 12-move witness](../tests/algorithms/test_mcts_forced_action.py)
now exercises the single-column MCTS shortcut and the final four rollout
steps directly. Appending this case to the migration coverage run restored
the exact set of covered lines in each package.

| Package | Covered before and after | Statements |
|---|---:|---:|
| Agents | 1,117 | 1,295 |
| Algorithms | 1,028 | 1,155 |
| Engine | 742 | 816 |
| Games | 5,497 | 5,996 |
| Total | 8,384 | 9,262 |

## Phase 0 and 1 checks on Windows

The 15 December 2026 reference archive of `11ff0c4` collected 1,191 Python
cases with Python 3.12.13 and CPU Torch. Of those, 1,175 passed and 16 skipped.
The updated tree passed 1,186 tests with the same 16 chance-node skips and
90.52% core coverage. Node 22.14 passed 63 tests before and 64 after.
Headless Edge passed all 12 Playwright scenarios twice with retries disabled.
The disposable negative control failed at the first click as expected.
See the [optimization inventory and timing workload](OPTIMIZATIONS.md).

## Earlier local results

The 12 December 2026 verification ran on Windows with Python 3.12.13.
The final Python run replaced a seed-dependent Schotten Totten skip with
a six-play sequence that reaches a legal claim.

| Check | Result |
|---|---|
| Python | 1,081 passed. The 16 skips cover games without a reachable chance node in the test setup. |
| Core coverage | 89.62% against an 85% threshold, measured before the final test-only change |
| Static analysis | Ruff lint and formatting passed. mypy checked 232 runtime files. |
| JavaScript | 62 tests passed |
| Browser | Headless Edge passed reconnect, Undo, spectator privacy, Atlas filters, export and PDF checks. |
| Packaging | Seven CLI game keys passed. All 262 installed files checked against the wheel matched the source. |
| Reproducibility | Seed 19 produced identical two-generation tuning histories, weights and validation results with one and two workers. |

The wheel and editable checks on 12 December reused local dependencies.
The previous day's [isolated installation](#local-gates-and-evidence)
used a fresh environment. The hosted matrix is tracked separately in
[GitHub Actions](https://github.com/nico-carvalho/GameEngine/actions/workflows/ci.yml).

## Automated checks

Run from the repository root in a virtual environment. Reinstall the
[`dev` extra](../pyproject.toml) after changing validation tools. Local checks
and GitHub Actions use the same versions of mypy, Ruff, pytest, pytest-cov
and Hypothesis. The same extra pins the web test client and its dependencies
so deprecation warnings remain errors during collection. The runtime
`web` extra keeps its existing version ranges. Include the `rl` extra when
checking learning code.

```bash
python -m pip install -e ".[web,dev,rl]"
npm ci
python -m ruff check .
python -m ruff format --check .
python -m mypy engine agents algorithms games cli experiments strategy interface rl llm visualization --python-version 3.12
python -m pytest --cov=engine --cov=agents --cov=algorithms --cov=games --cov-fail-under=85 -q -rs
npm run check:js
npm test
```

For changes to the Checkers action encoding, also run
`python -m tests.checkers_codec_stress`. For packaging changes, follow the
[installed-wheel job](../.github/workflows/ci.yml) and run
[the smoke test](../tests/wheel_smoke.py) outside the source checkout.
Use `python -P /path/to/checkout/tests/wheel_smoke.py` from the environment
with the wheel installed. The `-P` flag prevents test directories such as
`tests/games` from shadowing the installed packages.

## Manual release checks

### Game UI

Run `python -m tests.checkers_layout_smoke "<path to msedge.exe or chrome>"`
to measure the rendered board at desktop and narrow widths. The test
uses a temporary browser profile and loads the local shell and renderer.
If Edge on Windows returns an empty DOM dump, the command uses the local
Playwright dependency from `npm ci` to read the same page at both widths.

Start `python -m cli.serve_ui --host 127.0.0.1 --port 8000` and open
[the game UI](http://127.0.0.1:8000).

1. Play human-versus-heuristic in every two/multiplayer game, and play Solitaire
   manually. Verify selection, legal highlighting, invalid-move handling and
   terminal results. Exercise each supported player count for Kingdomino/Odin.
2. Observe an AI game and repeat representative turns with search agents.
   Check that status and controls remain responsive during thinking.
3. Undo after an AI response; confirm play returns to the intended human
   decision. Reconnect the WebSocket without refreshing the page and check
   ownership. The token is held in memory; a page refresh is a different case.
4. Connect a spectator without the owner token. Confirm it cannot act or see
   private hands/chance labels. Check history/replay as well as the live board.
5. Exercise distinctive rules: Schotten claims/ties, Checkers multi-capture and
   promotion, Kingdomino draft/rotation/discard, Odin pass/KEEP/new-hand flow,
   and Solitaire stock/reveal/foundation/repetition behavior.
6. Check a narrow viewport and record browser, game, seed if available, agents,
   action sequence, expected behavior and actual behavior for every issue.

### Strategy Atlas

Start with a fresh exploratory campaign. The game table and Atlas server
must use the same working directory as the campaign.

```bash
python -m cli.analyze_strategy run --game four_in_a_row --models random,heuristic --player-counts 2 --games 4 --max-intervention-arms 2 --run-id browser-smoke-01
python -m cli.analyze_strategy verify browser-smoke-01
python -m cli.analyze_strategy inspect browser-smoke-01
```

`--games` is per configuration, not an exact total match budget. Paired arms
and profiles add matches. This small run checks operation, not robust strategy
or agent strength. Reuse neither its ID for a new run nor its seeds as a later
independent confirmation set.

Open [the Atlas](http://127.0.0.1:8000/analysis), then:

1. Match summary counts and game/player labels against the inspected artifact.
2. Change model, budget and phase; check charts, independent counts, uncertainty
   and exploratory labels together. Use a separate Kingdomino run with
   `--player-counts 2,3` to exercise player-count filtering.
3. Export JSON/CSV and print; compare their scope and values with the selected
   view. Change filters quickly and check that stale responses do not win.
4. Inspect a recorded decision and replay it. Check legal alternatives and
   hidden-information boundaries with a hidden-information game campaign.
5. Check empty evidence, unavailable intervals, request failures and historical
   artifacts. Previous data must not remain mislabeled as a new selection.
6. Compare compatible current runs; incompatible historical comparisons should
   explain their rejection. Small/filtered campaigns must not invent robust claims.

## Historical campaigns

The 11 December 2026 comparison covered all 3,290 scheduled cases. The
12 December audit reproduced both aggregate summaries from the saved cases.
It rejected altered Atlas seeds and actions, a mismatched checkpoint digest,
and an incorrect Solitaire variant or status. All twelve Kingdomino pilots
also ran again. Resuming an interrupted copy restored the missing case and
preserved the other eleven.

Results use outcome schema 2. In rules/observation/action-codec order, the identities were
Checkers 3/2/2, Four-in-a-Row 1/1/1, Schotten Totten 3/3/1, Kingdomino 3/4/1,
Odin 3/2/1, classic Klondike 2/1/1 and legacy any-rank Klondike 1/1/1.

| Schedule | Cases | Result |
| --- | ---: | --- |
| September baseline | 730 | All assignments matched across 16 scorecards. Kingdomino AlphaBeta averaged 0.95 reward against Random and 0.40 against the current heuristic. |
| Four-in-a-Row RL | 1,024 | All assignments matched across 14 scorecards. Archived seat rewards agreed in 825 cases. Original training ancestry is unknown. |
| Kingdomino Atlas | 1,000 | All matches ended cleanly. All turn counts and 340 winning seats matched. Reward schemas differ. |
| Odin | 232 | All 212 frozen and 20 diagnostic games ended cleanly. On 16 previously inspected confirmation deals, paired gains were 0.25 for AlphaBeta (95% interval 0.0625–0.4375) and 0.4375 for fast MCTS (0.21875–0.625). |
| Kingdomino controls and release pilots | 220 | All 208 controlled games and 12 pilots ended cleanly. Every pilot matched its archived seed, seat, player count and model. |
| Solitaire ten-deal reference | 60 | Heuristic, AlphaBeta and MCTS won 2, 1 and 0 classic deals and 5, 7 and 0 legacy deals. On seed 20260937 the legacy heuristic won in 129 actions, including eight non-King moves to empty columns. Depth-two AlphaBeta reached the 1,000-turn cap on that deal. |
| Solitaire UI | 24 | All cases ran fresh. All four bounded and eight held-out cases met the per-case 150 ms p95 and 250 ms maximum gates on this shared host. Eight of twelve reference cases finished within the external budget. Four reached its 60-second cutoff. |

Against the frozen Random opponent, the Kingdomino candidate and control won 42/48 and 7/48
two-player games, 23/24 and 2/24 three-player games, and 30/32 and 0/32 four-player games.
Each arm took every seat. There were no shared wins, so the win fractions also give the mean rewards.

The 60 Solitaire reference outcomes comprise 15 wins, 20 repeated positions and 25 internal
turn caps. The separate September schedule includes two internal turn caps. These internal caps
stay in their original denominators, as do the four external UI reference cutoffs.

All 480 forced Atlas actions selected the archived tile ID. The corrected opener changed the acting
seat in 56. The per-ID eligibility file identifies the 424 with matching actor and opening tile IDs.
For within-version comparisons, every forced action matched its label and one of 120 unforced
controls by block, player count, seed, profile and seat policies. Paired estimates use the current
actor's reward and resample whole deals within player count and treatment. The remaining 400
unforced matches are included in the 1,000-match inventory. The archive arithmetic audit checked
5,330 rows and 313 raw cells across 144 reports with zero discrepancies. All 5,330 rows lack clean
status. All 283 two-model cells lack per-cell source fingerprints and 107 use a retired model.

## Local gates and evidence

The following checks describe the 11 December export.

The rule oracles passed on 161,029 reachable small-board Four-in-a-Row states and 261,234 standard
positions through ply eight, 24,804 Schotten formations, 41,664 proofs and 19,319 ownership cases,
8,268 Kingdomino placement sets and 24 completed flow games, 7,154 Odin hand/table cases and 1,541
scored hands across 240 games, 75,862 Solitaire positions, and 17,690 two-piece Checkers placements
plus 12,000 larger samples. On the fixed legacy Solitaire fixtures, depth-two AlphaBeta used
33/129/260 nodes at turn 20 for 1/4/8 sampled worlds. At turn 64 each setting made one physical
search of 2,811 nodes. Kingdomino's fixed 500-placement probe reproduced the same undo state with
zero legal-list enumerations in the direct validator.

On Windows with Python 3.12.13, the corrected export passed **1,069 tests** with **17 skips**
and **89.61% coverage**. Sixteen chance-node cases skipped for deterministic games and variants.
One seeded Schotten walk missed the claim phase. The next day's regression fixed the test. Ruff lint and formatting passed for the export
and mypy found no issues across 232 runtime files.

Node 22.14 installed the lockfile, checked 25 JavaScript files and passed 61 tests. All 44 CPU
Torch gate tests passed. Fresh Four-in-a-Row and Schotten datasets each completed one epoch.
The fresh Four-in-a-Row checkpoint scored 5/32 on its verified independent final holdout.
These runs provide diagnostic evidence only. Headless Edge 158 exercised reconnect with a pending AI
move, double undo, masked spectator state, later legal play, stale Atlas responses, filtering, match
detail, JSON and CSV downloads, and PDF output. Remote Vega rendering and the native print dialog
remain unverified.

## Scope and reproducibility

The [integration report](reports/integration-2026-12-10.md) records the
test domains, historical assignments and source manifest used before the
final corrections. The [documentation index](README.md#reports-and-archives)
links to earlier studies. Local logs and generated campaign databases are
excluded from version control.

The checks establish behavior on the recorded cases. They do not establish
exhaustive rule coverage or playing strength. Native narrow-screen layout,
the system print dialog, remote chart rendering, deployment and paid LLM
services require separate verification.
