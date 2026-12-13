# Regression findings and fixes, 9–10 December 2026

The following records cover the changes after the [baseline inventory](candidate-baseline-2026-12-09.md)
and [session fixes](packet-01-2026-12-09.md). The numbers identify the
original work packets. Test counts apply to individual changes on Windows
with Python 3.12.13 and Node.js 22.14.0. See the [integration results](integration-2026-12-10.md)
and [release checks](../VALIDATION.md) for the combined implementation.

## 02 — Schotten Totten turn progression

Draw entitlement tracks actual PLAY events, survives claims and
clone/undo, and clears on drawing or termination. Blocked actors are skipped
with or without cards in the deck; two blocked players draw under the existing
project convention. Skip checks examine at most the two seats. Winning claims
clear pending phases, expose no legal/chance actions and reject direct apply
without changing state. Rules and observation identities are now version 3;
native replay/data consumers using existing version checks reject old identities.
The neural tensor layout is unchanged; the public dict/key gains draw entitlement.

Authority: [IELLO base rules](https://iellogames.com/wp-content/uploads/2016/08/schottentotten_rulebook_EN_light.pdf),
pages 6–7 and 10–11: claims follow a played card before drawing and a winning
claim ends the game immediately. The base booklet does not adjudicate every
both-blocked state. Allowing claims without a playable card, skipping blocked
actors and retaining a draw when both are blocked are explicit project conventions.

Permanent evidence: `tests/fixtures/schotten_progression.json` retains only the
legal seed-1 and seed-6 action witnesses. `tests/test_schotten_progression.py`
checks both witnesses, conservation of all 54 cards, six-card limit, exact
apply/undo and clone, absorbing terminal state and stable rewards across 20 seeds.
Command files: `tests/test_schotten_progression.py tests/test_schotten_deep.py
tests/test_remediation_rules.py`: **74 passed**. Existing formation/proof tests
remain unchanged. Source: `games/schotten_totten/{state,game}.py`.

## 03 — Kingdomino tiles and draft order

Numbered tiles 20/21 corrected; full inventory checked independently.
The initial draft shuffles four physical kings, allowing six owner orders with
four labeled permutations each. Two-player 7×7 Mighty Duel uses all 48 tiles
and 24 picks per seat; standard 5×5 uses 24/36/48 tiles. Other board-size/player
combinations are rejected. CLI play accepts `--board-size`; browser setup now
offers Mighty Duel and restricts it to two seats.

Sampler/public keys include discarded IDs. Hidden setup removals remain
uncertain. Direct PLACE validation uses bounds/overlap/adjacency without
enumerating all placements; DISCARD requires no valid placement. Malformed
actions fail before mutation. Rules/observation versions are 3. Published setup,
turn order and Mighty Duel: [Blue Orange rules](https://blueorangegames.eu/wp-content/uploads/2023/04/Kingdomino-Rules-EN.pdf).
Middle Kingdom and Harmony remain enabled for compatibility.

`tests/test_kingdomino_corrections.py` covers exact corrected tiles, 96-half
terrain inventory, all 24 king permutations, complete supported decks, public
discard sampling, distinct public keys and counter-based no-enumeration apply/
undo. Focused command: that file plus `tests/test_kingdomino_deep.py`:
**58 passed**. Existing Kingdomino/no-cheating selection: **94 passed, 1 skipped**.

## 04 — Odin opening turns and pickups

Seeded RNG chooses the initial leader after dealing; subsequent
hand-starter rotation and penalties are unchanged. Rules version is 3.
Each public pickup is retained in minimum known holdings, removed when played
and cleared on a new hand. KEEP is publicly labeled in existing history; its
chosen identity is public under this contract. The sampler fills only unknown
slots, preserving known holders, own hand and card counts. Copy, snapshots,
undo and public information keys retain the facts. UI hands expose a separate
`known_cards` field, never an opponent's hidden hand.

Authority: [Odin English rules](https://ilo307.com/Public/img/catalog/Odin_Rules_EN.pdf)
specifies random first player, rotation, forced single-card pickup and choosing
one card from the previous visible set. `tests/test_odin_public_knowledge.py`
tests every eligible seat at 2–6 players with a controlled RNG, repeatability,
later rotation, forced pickup in 40 sampled worlds, removal/redeal, KEEP/undo
and public-key invariance under unrelated hidden allocations.
Command files: that file, `tests/test_odin_deep.py tests/test_no_cheating.py`:
**86 passed, 1 skipped**. Earlier Odin/CLI/rules selection: **130 passed, 1 skipped**.

## 05 — Checkers endgame clock

Sole occupation of the long diagonal by the lone king in eligible
three-piece-versus-king material starts a ten-ply maximum at setup or entry.
Once activated the deadline never extends on leaving or sharing the diagonal;
sharing before activation retains the 32-ply clock. This is the implemented
reading of [FMJD August 2024 Annex 1, article 6.3](https://www.fmjd.org/downloads/FMJD_Annexes_2024_8-sig.pdf#page=14).
The last-allowed-move capture/blockade win retains precedence over a draw.
Rules version is 3. Position-only repetition keys remain unchanged; search
identities retain remaining clocks/history. The separate 6.3-to-6.4 capture
clock interpretation remains unchanged.

The internal legal cache is an immutable tuple; every public call returns an
independent list. A draw check precedes cache reuse. Tests preserve successors
after pop/sort/clear on a sibling clone and after apply/undo. The old identity
assertions were changed to equality plus independence assertions.
Permanent witness: `tests/fixtures/checkers_diagonal.json` and
`tests/test_checkers_draw_clock.py`; ten legal quiet plies now draw for both
colors. Off-diagonal/shared controls, entry/exit, final/earlier wins, clone/undo
and search/repetition identity are covered. Command files: `tests/test_checkers.py
tests/test_checkers_draw_clock.py tests/test_remediation_rules.py`: **34 passed**.

## 06 — Klondike variants

`solitaire` is classic Klondike with King-only empty columns, rules
version 2. `solitaire_legacy` explicitly selects the reviewed any-rank variant,
rules version 1. Both keep draw-three, recycling and foundation returns.
The registry keys work through existing CLI, benchmark and UI factories;
the UI renders the identity, the CLI state names it, and scorecard metadata
records rules identity. States preserve the variant through cloning, search
keys and determinization. Public apply refuses a game/state variant mismatch.
One empty-column predicate serves generator, validator and rollout paths.

New diagnostic captures use `solitaire-decision-v2` and include the variant.
Known v1 captures can be replayed with an explicit `--rules-variant`; missing
identity is unknown until chosen. Explicit conflicting/unsupported identity
is rejected. Existing learning schema validation distinguishes rules 1 and 2.
No historical win-rate claim is transferred to classic rules.

Four any-rank-dependent historical tests now explicitly select the legacy
variant. `tests/test_solitaire_variants.py` adds both colors, ranks 7/12/13 and
waste/foundation/single/sequence sources for both variants, generator/apply/
rollout agreement, rejection rollback, clone/undo and identity/unknown tests.
Commands: `tests/test_solitaire.py tests/test_remediation_search.py
tests/test_cli_privacy.py`: **96 passed**; `tests/test_solitaire_variants.py
tests/test_scoring.py tests/test_view_adapters.py`: **94 passed**.
New games with the same seed have identical deals across the variants.

## 07 — Search symmetry and chance expansion

Four-in-a-Row IS-PUCT information keys preserve physical orientation
for both particles and raw action edges. AlphaBeta uses physical tree keys for
evaluators without a symmetry guarantee. Proven invariant native/weighted
Four-in-a-Row evaluators retain canonical TT keys and canonical action transforms;
custom evaluators may explicitly declare `symmetry_invariant=True`.

MCTS samples the complete positive chance distribution on each chance visit,
then reuses or lazily creates the chosen edge. Previously unvisited outcomes
do not receive forced equal traffic. Exact versus approximate bucket modes
remain explicit; zero-weight outcomes are never selected. Search RNG semantics
change: old campaign controls must retain their historical source fingerprints.

`tests/test_search_boundaries.py` covers mirrored full columns with reused
IS-PUCT particles, directional depth-two evaluators with TT on/off on both
sides, injected thresholds choosing common/common/rare and a 5,000-visit
expectation check. Existing bound, timeout, exception and multiplayer tests run.
Command files: `tests/test_search_boundaries.py tests/test_search_semantics.py
tests/test_remediation_search.py tests/test_four_in_a_row_deep.py
tests/test_no_cheating.py`: **80 passed, 1 skipped** (existing Schotten random
trace did not encounter a claim; direct claim regressions execute separately).

## 08 — Sampled worlds and search statistics

PIMC now reports the voted action, legal-action vote counts (including zero
votes), total physical work, elapsed time, logical worlds and physical searches.
It does not publish the last sampled world's value or continuation as the
aggregate result. Missing cutoff flags remain null; node totals sum reported
counters and publish the number of missing counters. Completed depth
is the minimum across measured searches; transposition counters are sums.
Singleton collapse is limited to proven unique Solitaire worlds and deterministic,
untimed, fixed-depth AlphaBeta without custom evaluation, ordering or sampling.
All sampler draws still occur, preserving the subsequent RNG stream.
`tests/test_determinization_reporting.py` exercises voting, Atlas consumption,
missing diagnostics, exclusion conditions and sampler-stream equivalence.
The saved legacy turn-64 position uses 2,811 nodes at 1/4/8 worlds with one
physical search; the early position still performs all requested searches.

## 09 — Match outcomes and benchmarks

Scoring and fair benchmarks share seat-relative outcomes: tied leaders draw,
lower tied seats lose. Current records retain termination reason, game metrics,
decision counts/timings, completion and eligibility. Strict external caps retain
partial results while still raising. Failed decisions and agent exceptions also
retain partial work, and malformed illegal actions cannot break error rendering.
Scorecards distinguish absent latency from measured zero and fail enabled latency
gates when measurement is unavailable. CLI displays unavailable latency explicitly.
Opening expansion now honors the requested number of base deals.
Paired and multiplayer marginal intervals resample complete seed blocks,
preserving seat and opening correlations; degenerate or insufficient evidence
is inconclusive. Marginal solo Wilson intervals use each policy's own independent
deal count (zero wins in two deals gives an upper bound about 0.658).
`tests/test_outcome_contract.py`, scoring and fair-benchmark regressions cover
these contracts. Metric version is 2; historical nullable fields remain unknown.

## 10 — Single-player promotion

Solo promotion executes both candidate and actual incumbent on identical cases.
With no saved incumbent it uses explicitly frozen built-in weights. Records keep
both parameter fingerprints and outcomes. Promotion requires complete eligible
pairs, positive mean gain and a positive lower bound from the declared paired
bootstrap. Tiny diagnostics cannot promote. Tuning honors the requested suite
and profile. Best-config writes serialize first and use fsync plus atomic replace.
`tests/test_solo_promotion.py` covers actual incumbent execution, identical and
failing candidates, fingerprints and the selected best file. No production
configuration has been promoted during this implementation.

## 11 — Teacher targets and seeds

Belief AlphaBeta reports support counts separately from MCTS visits. Its policy
labels derive from action values with recorded temperature and target generation
version 2. Episode-indexed deal, chance and policy seeds use `search-data.v2`;
seeded game recreation preserves options. CPU Torch is seeded before model
construction. `tests/test_learning_contract.py` verifies nonuniform supported
preferences and repeatable distinct opening deals; evaluation regressions compare
initial model weights. A real CLI run generated 84 current-schema examples from
two seed-19 Four-in-a-Row games. One CPU epoch trained 70 examples and validated
14 in a new scratch checkpoint directory, without changing defaults.

## 12 — Dataset validation

One validator enforces supported shapes, finite values/weights, legal masks,
normalized nonnegative policies, value range and perspective at ingestion,
preparation and training. Unknown legacy outcomes have no value-loss weight.
Grouping uses actual model features, including equivalence of 126/130 encodings
and mirrored CNN inputs, under `model_inputs.v3`. A packaged frozen 32-position
final corpus is disjoint from the former seed-0 training fixture. Training and
evaluation reject final-group overlap; checkpoints record train/validation keys,
final manifest digest and lineage/value-supervision verification. Old provenance
is readable descriptively and cannot satisfy the new promotion split contract.
Tests cover invalid targets, model-input collisions, mirrors and final overlap.

## 13 — Checkpoint evaluation

Top-three accuracy checks whether the teacher target occurs in the model's top
three legal predictions, globally and per tag. Ties choose the lower action ID
in both training and evaluation. Evaluation metrics are version 2.
All public policy/value loaders, including neural MCTS, use the same checkpoint
reader and reject incompatible rules and board/network shapes before inference.
`tests/test_evaluation_contract.py` exercises asymmetric rankings, all loader
entry points and Torch initialization. The fresh one-epoch checkpoint passed
lineage and final-set independence checks; its final tactical accuracy was
5/32, so it supplies pipeline validation and no strength recommendation.

## 15 — Optional experiments

A27's duplicate Odin snapshot restores were removed after seeded exact-undo
regressions were in place. A28's Kingdomino chance-bucket documentation now
states that crown side and draft identity can change downstream value.
Middle Kingdom and Harmony remain enabled, preserving compatibility. No new
two-king heuristic, rollout ablation, adaptive Solitaire allocation or Checkers
capture-clock interpretation is adopted without the separate evidence required
by the plan. These are optional experiments, not unresolved defect fixes.
