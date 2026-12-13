# Validation and release checks

## Latest local results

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

Run from the repository root in a virtual environment. Include the `rl`
extra when checking learning code.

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

## Manual release checks

### Game UI

Run `python -m tests.checkers_layout_smoke "<path to msedge.exe or chrome>"`
to measure the rendered board at desktop and narrow widths. The test
uses a temporary browser profile and loads the local shell and renderer.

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
