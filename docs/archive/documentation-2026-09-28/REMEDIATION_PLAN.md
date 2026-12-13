> Historical snapshot preserved on 28 September 2026. Dates, metrics, commands and worktree status below describe earlier work, not current instructions. Start with the [documentation index](../../README.md).

# Game engine remediation plan

Prepared 9 September 2026 from [CODEBASE_REVIEW.md](CODEBASE_REVIEW.md). Covers the original R01–R24 and follow-up R25–R29, plus the earlier architecture, UI-filter, confidence-parameter, and magic-number recommendations.

Status: **reviewed implementation completed, including G01–G07, on 11 September 2026**. The final implementation record below supersedes the 10 September reopened-acceptance checkpoint. Completion refers to the bounded fixes and regression evidence recorded here; it is not a claim of exhaustive correctness. Optional architectural moves remain deferred.

Document-review gaps are included in the existing packages: timeout-result handling (2), executor-worker ownership (3), complete Kingdomino observations and external validation-data checks (5), and independent confirmation with honest uncertainty (6). The final audit also covers action-mask contracts, evidence consumers, artifact compatibility, and implementation dependencies. These extend R01/R03/R11/R12/R17/R18/R19/R22/R25/R26. Their current acceptance status is recorded below; inclusion in the plan is not evidence of completion.

## Constraints

- Preserve all six games, existing agent choices, human play, undo, replay, analysis, training commands, and configurable budgets.
- Fix incorrect behavior without removing a feature to make a test pass. Make training demonstrations honest while keeping them accessible.
- Use local functions and existing classes first. No new service architecture, rules DSL, plugin framework, event bus, or dependency-injection container.
- Avoid a broad rewrite of `Game`, all agents, or every execution loop. Extract a shared helper only when at least two real callers need the same behavior.
- Keep performance optimizations that have a measured purpose. Require them to agree with straightforward reference behavior.
- Separate rule changes, representation changes, statistical changes, and cosmetic cleanup into reviewable patches.
- Preserve existing work and historical artifacts. Record new rules/encoding/analysis versions where semantics change; do not mix incompatible runs or silently overwrite old results.

Preserving features does not mean preserving a demonstrated bug. Published game rules are the default target. If repository documentation establishes an intentional alternative, name and retain that variant; do not automatically create a compatibility variant for every accidental defect.

## Current acceptance status and next work

The numbered packages below remain the implementation requirements. This table records the current result. The original G01–G07 evidence and acceptance requirements are retained beneath it; their implementation resolution is recorded at the end of this document.

| Package | Current status | Evidence / scope |
|---|---|---|
| 1 — State restoration | Implemented; existing regressions pass | Bounded fixtures, not exhaustive state-space coverage |
| 2 — Search results/reuse | Implemented and verified | G07 targeted timeout, chance and consumer regressions pass |
| 3 — Live sessions/privacy | Implemented; existing regressions pass | No additional defect reproduced in this audit |
| 4 — Rules | Implemented; bounded rule/transition evidence | No new rule change proposed in this audit |
| 5 — Data/representations | Implemented and verified | G01 semantic validation before learning/resume; G07 external-data edge cases |
| 6 — Statistical evidence | Implemented and verified | G03 persisted confirmation; G05 independent/finite statistical consumers |
| 7 — Campaigns/provenance | Implemented and verified | G02 supported readers; G04 parent schedule; G05 effective policy metadata |
| 8 — Analysis UI | Implemented and verified | G02 historical views, G03 exploratory filters, G06 scoped exports and summary |
| 9 — Installed releases/training | Implemented and verified | G07 installed resources and configuration precedence; actual RL tests |
| 10 — Simple cleanup | Local cleanup implemented; architecture moves deferred | G05 records actual inference settings; existing layers retained |

G01–G07 were implemented within the existing packages. The following gap descriptions record the 10 September audit, before those repairs; see the final implementation record for current behavior and verification.

### G01 — Enforce semantic versions at training boundaries (P1; package 5, R17)

**Evidence:** `rl/search_data.py:650` reads version metadata without checking it. Schotten training validation at `rl/schotten_totten_mlp.py:194` checks lengths only. A correctly sized example with rules, observation and codec versions all set to **999 is accepted**. The checkpoint loader's input-size check is useful but does not detect same-size semantic changes; Schotten checkpoint saving currently omits these semantic version fields. Generation of version fields is not load-time enforcement.

**Small repair:** validate game identity and supported rules/observation/codec versions at the existing training consumers before model creation or output writes. Persist the same fields in new checkpoints and validate on load. Keep raw historical parsing available for inspection; missing versions must be explicitly classified as legacy, never inferred to be current solely from dimensions. A narrowly documented legacy path can retain known-compatible data without making it promotion eligible. Reuse an existing metadata helper only where multiple active consumers need it; do not build a migration service for games without a learner.

**Acceptance:** current examples/checkpoints load; unsupported or conflicting versions, mixed schemas and wrong-game examples fail clearly even with matching dimensions. Legacy inspection remains possible. Refusal precedes optimizer/model/output mutation. Add permanent regressions to the search-data and learner suites.

### G02 — Guard historical analysis and replay (P1; packages 7–8, R19)

**Evidence:** resume/merge and cross-run version comparison have guards, but `StrategyCatalog.get_run` recomputes filtered or missing-JSON analysis using current code without validating the source artifact's versions (`strategy/service.py:39`). `replay_match` constructs the current game without a rules/codec check (`strategy/replay.py:23`). Matching version dictionaries in `compare_runs` do not establish that the reader supports those versions; two missing version dictionaries also match. Cached historical reading must not be confused with verified replay or fresh current-semantics inference.

**Small repair:** keep archived JSON, metadata and event inspection readable and labeled historical/unverified. Before recomputing analysis or replaying, check the versions relevant to that operation against the current supported game and analysis versions. Unknown/incompatible artifacts must receive a clear unsupported-operation result, not new robust claims or verified replay. Compare historical artifacts only as explicitly historical descriptive results; no automatic migration, file replacement or promotion.

**Acceptance:** matching current artifacts still analyze/replay; missing, differing and unsupported-but-equal version dictionaries cannot enter current inference or verified replay. Exercise both cached JSON and missing-JSON paths, filters and comparisons. Artifact bytes remain unchanged on reads/refusals.

### G03 — Finalize confirmation once and keep filtered views exploratory (P1; packages 6–8, R12/R19)

**Evidence:** the synthetic confirmation fixture still reports **robust** with run status `running` and rules/analysis versions 0. `_claims` (`strategy/analysis.py:952`) does not check run finalization or version support. Its `frozen_claim` is constructed on each analysis call; naming it frozen does not persist a one-time campaign specification. Filtered API calls invoke `_claims` again, including after phase-dependent match selection. The runner calls `persist_analysis` before marking the run complete, so simply adding a `status == complete` condition would break finalization.

**Small repair:** after validating the planned confirmation schedule, have the existing runner finalization path persist the discovery-defined claim specification and confirmation result in existing run/analysis storage. Make reads reuse that result. Gate confirmation on supported semantics, completed fixed confirmation collection, required clean blocks and the frozen test family. Running/failed/unverified campaigns and post-hoc filters remain descriptive; they must not produce new robust qualifications. Preserve existing serial exploratory precision stopping; it currently disables robust qualification and this conservative behavior remains intentional. No additional scheduler or claim service is needed.

**Acceptance:** tests call the public runner/catalog as well as `_claims`. Running and failed runs, partial confirmation, changed filters and legacy versions cannot qualify. A completed current campaign with sufficient independent evidence can qualify. Changing holdout outcomes cannot change the stored discovery specification; repeated reads are identical and do not rewrite it. Invalid treatment arms remain non-rejections in the frozen multiplicity family. Finalization order is tested explicitly.

### G04 — Partition one campaign schedule, including interventions (P1; package 7, R18/R20)

**Evidence:** with 4IR, random agents, seed 42, an exact 120-match budget and default planner settings (`intervention_arms=4`, `intervention_fraction=0.48`), one and two shards both use 64 observational seeds but assign **different intervention seeds**. One shard intervenes on 42–53, 55 and 60; two shards on 42–47, 49 and 74–80. `_seed_plan` selects quotas separately within each shard. The existing regression checks holdout membership and nonoverlapping seeds, not intervention assignment equality. `run_parallel_strategy` also requires exact actual counts while permitting a specification with precision stopping that can legitimately produce fewer discovery matches.

**Small repair:** compute the parent seed/holdout/intervention/treatment schedule once, then partition those existing blocks. Reuse the stored schedule for execution, provenance and resume; do not recalculate quotas from shard size. Keep exact-budget parallel campaigns fixed-work and reject `target_ci_half_width` before creating a destination or workers; serial adaptive discovery remains supported. Report insufficient confirmation coverage as exploratory/unavailable, not as achieved coverage.

**Acceptance:** changing worker/shard count for the same parent plan preserves seed assignments, treatments, model/profile coverage, confirmation blocks and exact match totals. Test odd/nondivisible budgets, small budgets, seed-dependent arm counts, all supported player counts, compatible merges and early rejection of unsupported adaptive parallel requests. With fixed-work agents, serial execution of the same parent schedule and merged execution agree; do not require equality between runs whose public budget/settings differ.

### G05 — Finish statistical consumers and finite-input validation (P1; packages 6–7, R11)

**Evidence:** an initiative claim reports **160 samples for 40 unique discovery seeds** across four instruments (`_claims`); its confidence interval is already seed-clustered, so the count is inconsistent. `cluster_sign_flip_p` accepts blocks containing NaN and returns **0.0004997501249375312**, instead of rejecting invalid input. Match loading filters non-finite rewards, but that does not satisfy the helper's public finite-input contract. `_opening_observed_effects`, `_causal_treatment_effects` and runner `_causal_precision_reached` still have independent aggregation paths: the latter two do not reuse the planned-arm completeness filter, and opening helper means are not consistently grouped by seed. The recorded `bootstrap_samples=500` also does not describe initiative's 1000 draws or sign-flip's 2000 draws.

**Small repair:** reject non-finite values before all statistical comparisons/resampling. Report unique seed counts separately from raw matches/decisions in claim payloads and exports. Reuse existing seed grouping and planned-arm eligibility for opening agreement and precision consumers, preserving equal instrument weighting. Name and record the actual estimator-specific draw counts, seeds, confidence and multiplicity policy; a single metadata number must not describe different computations. Remove obsolete duplicate calculations where shared results already exist.

**Acceptance:** NaN/positive or negative infinity raise clear errors without a p-value; empty, singleton and degenerate evidence retain the documented unavailable inference behavior. The 160/40 fixture reports 40 independent seeds. Duplicating decisions or same-seed lineups does not change claim weights, agreement or precision gates. Missing/unclean planned arms are excluded consistently by every consumer and cannot satisfy a precision gate. Metadata matches the settings actually used. Existing sufficient-evidence positive fixtures still pass.

### G06 — Align Atlas scope, summary and exports (P2; package 8)

**Evidence:** the player-count selector filters charts/claims locally, but JSON export serializes `chartPayload || payload` with all player counts (`interface/static/analysis.js:158`). `renderSummary` runs for the original payload and is not refreshed by filtered chart requests; printed reports can therefore mix scopes. The latest JavaScript test verifies a mocked chart payload's effect/CI/count, not backend filtering, the summary or JSON export. Phase filtering also selects matches by observed decisions; such a subset cannot silently redefine the campaign's confirmation population (G03).

**Small repair:** represent the effective display/export scope explicitly using existing fields. Export the selected player/model/profile/phase evidence, while keeping the original run specification clearly identified as source metadata. Refresh scoped summary content, or label any retained full-campaign overview explicitly. Filtered claims are exploratory or clearly separated original campaign claims, following G03. Keep one API and existing components.

**Acceptance:** use an actual multi-player-count, multi-model/profile API fixture; switch runs and filters, inspect summary, charts, claims, JSON, CSV and print content. Values, intervals, independent counts and scope labels agree. Failed/stale requests cannot relabel old data as the newly requested scope. Unsupported historical filters follow G02.

### G07 — Complete the promised acceptance evidence (P2; packages 2, 5, 9)

**Evidence gap, not a reproduced production failure:** permanent search regressions cover the equal-probability chance counterexample and immediate iterative timeout, but do not demonstrate every promised boundary. The wheel smoke verifies returned payloads/routes/assets/defaults and malformed custom JSON, not every valid override or browser game interaction. External-validation regressions cover copied identical and mirrored examples plus disjoint training, not every separately listed same-path/partial-overlap case. The 10,000-board codec stress result and timing probes are local scratch evidence, not permanent tests or exhaustive proofs.

**Small completion:** add focused fixtures for unequal/reordered chance outcomes; a timeout during a deeper iteration after one completes; terminal roots, legal-versus-selected coverage and strict-JSON serialization through teacher/belief consumers. Add same-path and partial-overlap external validation fixtures. Extend installed-wheel checks with valid local/custom configuration precedence, missing custom configuration and expected asset existence. Record the exact smoke scope; do not describe it as a complete browser playthrough. Retain a reproducible seed/script for codec stress if continuing to cite its exact counts.

**Acceptance:** the named cases run under the conda interpreter with actual RL dependencies. Run full Python/JS integration and outside-checkout wheel validation after functional fixes; record new totals, skips and baseline-relative static checks. Remote CI execution, paid APIs, deployment and long tournaments remain separate, unperformed validation. Existing lint/type debt and optional architecture moves are not hidden prerequisites.

## Ordered work packages

| Order | Work package | Findings covered | Dependency |
|---|---|---|---|
| 1 | Restore state safely | R01, R04, R16, R29 | None |
| 2 | Correct search values and reuse | R02, R03, R15 | 1 |
| 3 | Protect UI visibility and turn progression | R05, R21, R22 | 1 |
| 4 | Reconcile game rules | R06–R10, R14 | 1; validate with 2 |
| 5 | Repair observations, codecs, and dataset partitions | R13, R17, R25, R26 | 4 for Kingdomino observations and Checkers routes; data fixes can proceed independently |
| 6 | Make statistical evidence trustworthy | R11, R12, R18; confidence-argument defects | Independent implementation; final campaigns after 2 and 4 |
| 7 | Make campaign planning, provenance, and tuning consistent | R19, R20, R27, R28 | 4–6 before new results |
| 8 | Make analysis filters and displays truthful | Earlier analysis-UI findings | 6–7 |
| 9 | Repair installed releases and training command behavior | R23, R24 | 5 for learning validation |
| 10 | Consolidate defaults and simplify proven duplication | Earlier architecture/magic-number recommendations | Local fixes alongside their callers; broader extraction after correctness |

Each row can contain a few small patches. For example, correct each game's rules separately rather than submitting one large multi-game rules change.

Add the minimal artifact-version fields needed by a semantic change in that same patch; do not defer them until package 7. Package 7 completes compatibility enforcement. New published campaigns wait for every applicable gameplay, search, representation, analysis, and provenance fix, including package 7 itself. Historical runs remain readable with their original versions and limitations.

## 1. Restore state safely

**Changes**

- Put `try/finally` around every mutating recursive search branch, including chance, single-player, MaxN, and minimax recursion. Audit ordering/evaluator callbacks for the same pattern.
- Restore Odin's acting player in KEEP undo.
- Save and restore Kingdomino's exact removed-tile index and pending-draw state; include the last draw that changes phase. Inspect Odin DEAL ordering for the equivalent restoration requirement.
- Make Checkers' fast evaluator obtain its required legal actions consistently. Keep its existing tactical behavior; avoid a cache-dependent switch between static and extended evaluation.

**Acceptance**

- Cancellation and evaluator exceptions leave input state, actor, phase, legal actions, and deterministic chance behavior unchanged.
- Apply/undo round trips pass for every action kind and transition boundary in all six games.
- Warm-cache and cold-cache evaluations agree.

Use the existing scratch probes as regression examples, then move only the necessary cases into the permanent suite. Do not compare incidental cache object identities when comparing state semantics.

## 2. Correct search values and reuse

**Changes**

- Start with exact full-window evaluation of chance children. Keep chance sampling as an explicitly labeled approximation. Reintroduce more aggressive chance pruning only if a measured need and differential tests justify it.
- Add explicit bound semantics to root scores after auditing each producer. Preserve ordinary AlphaBeta pruning for choosing a move. Distinguish a complete finite-depth value from a solved-game result; sampled chance, beam/action restrictions, and MCTS estimates retain their approximation labels. Report coverage against legal actions as well as the selected search subset.
- Give belief aggregation and supervised target generation an exact-root-score path; neither should average an unlabeled upper/lower bound.
- Define timeout results separately from state restoration. All published numeric values must be finite or `None`; never expose `NaN` or infinity. If no root action was evaluated, return a deterministic legal fallback, `root_value=None`, and no fabricated action values. At a terminal root, use the terminal-result contract instead of inventing a legal fallback.
- Use existing result metadata to identify timeout, completed depth, and whether root-action coverage is complete. For iterative deepening, retain the last fully completed iteration when available. Otherwise mark partial results explicitly; exact-score consumers must skip an incomplete target or use a documented valid fallback, not treat missing actions as zero or average unequal action coverage as complete evidence.
- Include relevant Checkers repetition history in its exact reuse key. Prefer a simple immutable representation before inventing incremental hashing.

**Acceptance**

- Small deterministic and stochastic trees match a reference minimax/expectiminimax implementation, including unequal probabilities and reordered children.
- The `0.4` versus `-0.05` probe chooses correctly; the `-1` subtree is not exported as an exact `0.3`.
- Same-key states have equivalent relevant continuations; the repetition-history probe no longer aliases.
- Existing public move-selection calls still work and extra full-root-score work is limited to callers requesting those scores. Measure the separate cost of the chance-correctness fix where relevant.
- Inject expiration before the first action, partway through root scoring, and during a deeper iteration. Verify legal fallback selection, finite-or-null values, truthful completion metadata, preserved input state, and retention of the last completed iteration where available.
- Serialize timeout results with strict JSON handling and exercise their training/aggregation consumers. No non-finite value or falsely complete target may escape into a dataset or report.

## 3. Protect UI visibility and turn progression

**Changes**

- Resolve the viewer once per message. Apply that perspective to board data, legal actions, schemas, history, and chance labels.
- Keep private chance records internally for correct replay/undo, and emit appropriately redacted descriptions to other viewers.
- In human-versus-AI play, undo back to the preceding human decision, including intervening chance and AI steps. Keep human-versus-human takeback semantics explicit.
- Give each session one advancement task and a revision counter. The existing advancement lock retains exclusive ownership across the executor worker; synchronous live mutations stay on the event loop. Search a clone and accept a result only if its revision still matches. Do not add a second mutation lock without a demonstrated need.
- Track the actual executor worker until it finishes, independently of cancellation of its awaiting coroutine. Keep the same mutable agent exclusively owned by that worker: do not reset it or start another search on it while the previous worker is running. Retain and observe the worker future so completion and exceptions are handled even when its original awaiter is cancelled.
- Undo or cancellation invalidates the session revision immediately. Discard an obsolete worker result, then release agent ownership only after worker completion; reset agent search state if needed before resuming. Use existing search deadlines or cooperative cancellation where available rather than attempting to kill a Python thread. Shutdown prevents new submissions, cancels queued work, and lets running workers finish without publishing session updates.
- Route updates through the session's current listeners. Disconnecting one socket should stop its delivery, not abandon session progression. Preserve the existing WebSocket protocol where possible.

**Acceptance**

- Changing an opponent's hidden cards cannot change any unauthorized outbound private details.
- Undo gives the human an actionable state after one click in a normal human/AI exchange.
- Two subscribers cannot observe hypothetical search boards or commit stale moves after undo.
- Reconnect receives a coherent current snapshot and subsequent updates; shutdown cleans up advancement tasks.
- Use a controllable blocking test agent to undo/cancel while its executor worker is running, then request advancement again. Assert at most one concurrent search per agent, no reset during that search, no stale move applied, and normal progression after the worker exits. Also cover worker exceptions and shutdown with queued and running work; avoid sleep-based race tests.

This requires a small session owner, not a distributed queue or persistence service.

## 4. Reconcile game rules

**Changes**

- **Odin:** restrict normal openers to one card, scope the full-hand exception to the leader, and track the required next-hand starter. Recheck KEEP and multi-player pass cycles after the corrections.
- **Kingdomino:** represent the current row and next row. Implement each king's placement followed by selection before the next king acts. Cover two-player/two-king, three-player, four-player, and final-row behavior.
- **Schotten Totten:** store formation completion order; use played-card-only evidence for public claims. Keep the actor-conditioned pool for belief sampling under a distinct helper.
- **Checkers:** retain captured pieces as blockers until the sequence is finished; enforce maximum legal capture; reset the non-progress clock on every man move. Check special endgame draw rules against the intended international ruleset and implement any missing required cases separately.

**Acceptance**

- Tests use independent published examples and the review's counterexamples, with both seats and relevant player counts represented.
- Clone, undo, observations, keys, and replay include any new rule state.
- Games remain playable to completion with the same entry points and UI features.
- Changed rule semantics are recorded in new experiment provenance. Earlier strategy conclusions are not presented as estimates for the corrected rules without rerunning them.

## 5. Repair representations and learning data

**Changes**

- Construct synchronized 4IR states from planes; do not directly edit a public grid while leaving internal masks stale.
- Use one small shared position-group split helper for the training loader and dataset-preparation CLI. Canonicalize supported symmetries, assign whole groups, and never move one duplicate across partitions to force a nonempty split.
- When too few distinct groups exist, report that validation cannot be formed. Preserve training data; do not label overlapping data as held out.
- Validate an explicitly supplied validation file against the actual raw training corpus using the same canonical position keys, before augmentation, model updates, or output writes. Check contents even when paths differ or sidecars claim `held_out=True`. Reject overlap with an actionable error; keep training without validation available as an explicitly selected mode.
- Derive held-out provenance from verified separation and bind it to both dataset fingerprints and the canonicalization version. Update scoring/promotion consumers as well as preparation and training. On resumed training, include prior training corpora when verifying independence; unknown legacy lineage remains unverified for promotion rather than being silently certified. Use existing checkpoint/sidecar metadata, not a new lineage service.
- Encode Kingdomino's full legal coordinate extent. Prefer the simple castle-relative extent described in R25. Version the observation schema and check it on data/model load.
- Include the active domino and the observable turn context, not only the board area. Encode the acting player, king/placement position, distinct decision phases, and visible current/next rows required by the corrected rules in package 4. Include publicly visible pending draws where relevant; keep hidden future tiles out of the observation. Update the tensor layout, dimensions, and schema version together so the same placement coordinates remain tied to the correct active domino.
- Recheck Checkers route collisions after the capture fix. Canonicalize equivalent resulting moves first. If distinct results still share endpoints, add a game-local complete-move codec and update its mask/serialization consumers together. Do not fix ambiguity by silently taking the first route.

**Acceptance**

- Every legal board cell is represented, including off-center Kingdomino positions.
- Regress the constructed Kingdomino pair with the same actor and board but active tile 8 versus tile 29: their observations must differ, and applying the same placement coordinates must produce the corresponding terrain. Extend this to phase boundaries, consecutive kings belonging to one player, and visible row changes under the corrected rules. Do not require observations to distinguish states differing only in hidden future tiles.
- Every exposed legal action ID decodes consistently, lies within `num_distinct_actions`, and corresponds to a legal mask entry. Mask width is fixed for the declared game/codec schema; within the same state, distinct move results cannot share an ID, and invalid IDs decode as invalid. IDs may be reused across states as the existing API permits. Equivalent routes may share a canonical move. Full route information survives UI and event serialization.
- Train/validation canonical position sets are disjoint, including duplicates and reflections.
- Exercise both automatic split entry points and the explicit validation-file path: same file, copied file, partial overlap, mirror-only overlap, and genuinely disjoint files. Verify rejection occurs before training/output writes, and misleading sidecar flags cannot bypass it. A validation sidecar for one training corpus cannot certify a different corpus or unknown resumed history.
- A repeated immediate-win query gives the same tactical label.
- Existing 4IR column IDs remain unchanged. Incompatible dataset/model schemas fail clearly and historical files remain available.

The final Checkers codec choice is a bounded implementation decision: characterize collisions after R06 before adding a larger representation. The requirement is lossless move behavior, not a particular new abstraction.

## 6. Make evidence trustworthy

**Changes**

- Define the sampling unit and pooled weighting explicitly. Bootstrap independent match/seed blocks within model/profile strata and calculate pooled estimates inside each replicate. Preserve genuinely matched seeds/arms together, including across strata when shared by the design. Exclude and count incomplete pairs or non-clean matches; do not impute missing rewards as zero.
- Keep decision counts as descriptive counts. Do not treat repeated terminal rewards from one match as independent observations. Apply this throughout initiative, observed/causal maps, strategy-family evidence, numeric associations, claim qualification, and runner precision checks, then propagate matching metadata to reports/exports/UI.
- Separate discovery rows from holdout rows before selecting claims. Freeze treatment/claim definitions, directions, practical thresholds, weighting, required model/profile coverage, and the family of confirmation tests using configuration and discovery only. Evaluate frozen claims on holdout separately; any later combined descriptive estimate must not feed discovery or confirmation gates. Keep zero-holdout runs explicitly exploratory.
- Require eligible independent holdout blocks meeting the configured minimum per required stratum, valid uncertainty, and the declared practical-effect rule before reporting robust claims. Two family names and two budget names in aggregate do not establish cross-budget stability: compare the required models at common profiles. Missing coverage cannot count as agreement; limit conclusions to supported scope.
- Reserve disjoint discovery and holdout seed blocks before sharding, including intervention arms. Freeze the confirmation budget and evaluate it once; adaptive precision stopping remains available for exploratory discovery. It must neither consume/cancel confirmation blocks nor turn repeatedly inspected ordinary intervals into confirmatory evidence. Freeze claims once from campaign-wide discovery, not separately per shard, and save the specification in existing run metadata.
- Compute quantiles from the requested confidence level, including bootstrap endpoints. Validate confidence, resample count, sample eligibility, and finite inputs. Singleton or zero-variance empirical samples do not establish zero uncertainty: initially retain the point estimate and mark inference unavailable, unless a justified bounded-outcome interval is used. Empty evidence has no point estimate either. Do not invent epsilon-width intervals or pseudo-observations.
- Do not derive normal p-values from arbitrary percentile intervals. Use a test justified for the estimator and sampling design, or mark the p-value unavailable. FDR, precision stopping, robustness gates, JSON serialization, comparisons, and displays must handle unavailable inference explicitly; it cannot pass a significance or precision gate. Apply FDR to the frozen test family, not a subset selected by favorable results; unavailable tests remain non-rejections without shrinking that family's multiplicity count after inspection.

**Acceptance**

- Duplicating decisions within matches does not falsely narrow uncertainty in any evidence surface; two identical noisy model estimates retain sampling uncertainty after pooling.
- Changing only holdout rows cannot change discovered claims or their frozen definitions. Regress two instruments with 10 discovery effects of `-1` and 30 holdout effects of `+1` each: the current pooled `+0.5` must not qualify as confirmed discovery. Test initiative and opening/strategy claims, including treatment selection.
- Zero holdout data, two-match examples, missing required strata, and diagonal-only model/profile coverage cannot receive a broad robust label. A genuine sufficiently supported discovery/confirmation fixture can still qualify.
- Thirty independent identical wins, losses, or draws cannot create `[effect, effect]` certainty, p-value zero, or precision stopping solely from empirical variance zero. Cover empty/single-block data, unavailable inference through FDR/report/UI consumers, and strict JSON serialization.
- Serial and sharded default plans preserve the same disjoint seed partitions and intended confirmation interventions, even when discovery stops early. Confirmation is evaluated against the frozen specification without repeated-look stopping.
- Requested 90%, 95%, and 99% intervals use the corresponding quantiles; for the same data and resampling draws, wider confidence levels cannot narrow an interval. Invalid inputs fail clearly.

Start with existing standard-library statistics and bootstrap code. A new statistical package is unnecessary for these corrections.

## 7. Make experiments reproducible and correctly labeled

**Changes**

- Save resolved weights, effective budgets, rules/encoding/analysis versions, source fingerprint, seed schedule, and frozen evidence policy. Check compatibility before resuming or merging shards; enforce shared semantics while permitting the seed/budget partitions declared by the parent plan. Unknown versions cannot silently inherit current semantics.
- Allocate shard budgets over actual model lineups and profiles. Preserve requested comparison profiles. Handle budgets too small for the requested coverage with an explicit validation error before launching work.
- Remove invalid Checkers horizontal map folding; start with actual coordinates. If actor-relative display is retained, transform both coordinates and verify playable-square parity.
- Clarify whose mobility `mobility_after` describes.
- For rotating tuning batches, return the best member of the final evaluated population, whose candidates were scored on the same batch. Keep existing elitism, fixed-batch best-ever behavior, and independent validation. Label selection fitness with its batch/generation; historical scores remain history. No extra shortlist, selection batch, or candidate archive is required.
- Expose effective time/iteration stopping settings in reports. A fixed 25 ms profile must not be described as if its nominal iteration count were its enforced work budget.

**Acceptance**

- Multi-model/multi-profile shard totals match their declared budget exactly, without dropping configurations silently.
- Resume rejects changed code/weights/semantics or starts an explicitly separate run. Merging rejects incompatible shard provenance before aggregating results; compatible partitions still merge. Historical artifacts remain readable as historical evidence.
- Checkers map cells correspond to playable coordinates and no nonexistent mirrored evidence is invented.
- A stale historical score cannot defeat a better candidate merely because the evaluation batch changed.
- The rotating-batch A/B probe selects B on the final batch; fixed-batch behavior and sequential/parallel selection agree under deterministic evaluation. Validation does not silently retune the selected candidate.
- Same seed and same fixed-work settings reproduce results; timed runs disclose their runtime-dependent work counts.

## 8. Correct the analysis UI

**Changes**

- Reset internal filter state when loading a new run and keep controls synchronized.
- Apply supported phase/model/profile filters consistently. Disable a filter when the available aggregate cannot support it.
- Present estimates with matching intervals and independent sample counts. Do not recompute only a mean while retaining incompatible pooled metadata.
- Keep raw exports and displayed scopes consistent.

**Acceptance**

- Switching runs after selecting filters shows exactly the selected scope.
- A displayed estimate, interval, and count refer to the same filtered evidence.
- Empty evidence displays as unavailable, and filtered maps contain only supported cells.

Use the existing server and JavaScript components. Add an aggregation endpoint only if the current payload cannot carry the required correctly scoped estimates without excessive duplication.

## 9. Repair releases and training commands

**Changes**

- Declare UI templates/static resources and bundled default weights as package data. Resolve defaults relative to package resources; preserve existing explicit override and supported local-configuration precedence. Invalid explicit configuration must fail clearly rather than silently select bundled weights. Keep generated outputs outside installed package resources.
- Build resume paths with `Path`.
- Keep generic self-play as an explicitly identified collection/demo mode until it has a real learner. Never print that a policy was trained when no parameters changed.
- Where generic transitions are retained, store meaningful immutable state/observation snapshots, sample chance by declared probabilities, and enforce a named stopping limit.

**Acceptance**

- A wheel installed in an isolated environment serves every game's UI while launched outside the source checkout. Default resolution agrees with the documented precedence inside and outside the checkout, including valid and invalid overrides.
- CLI help and output identify actual training versus demonstration behavior accurately.
- Real 4IR training and resume are tested with the RL dependencies installed; skipped tests cannot be counted as validation of that path.

## 10. Consolidate only demonstrated duplication

Default resolution, shared helpers already needed by correctness fixes, and truthful factory names are concrete cleanup. Module moves, policy extraction, and new protocols below are optional candidates: leave them out unless an actual dependency or maintenance problem justifies the change. File size alone is insufficient. None is a prerequisite for accepting a bug fix.

**Changes**

- Resolve duplicated depth defaults, including Solitaire's `2` versus `3`, in one existing configuration owner.
- Name practical-effect, bootstrap, and stopping policies; document their units and save effective values. Keep board geometry and genuine rule numbers near their games.
- Extract shared split and quantile helpers established above. Reuse descriptor metadata across registries without importing UI dependencies into the core.
- Consider moving experiment orchestration out of `engine.parallel` if a usage audit confirms the layering benefit and callers can be preserved with a thin compatibility import.
- Consider placing reward-domain conversion in an existing lower-level shared module to remove game-to-search imports; do not create a package hierarchy just for this helper.
- Extract large policy or claim-qualification sections only where this gives a clear responsibility boundary. Keep `Game` as the public facade; introduce smaller protocols only for consumers that demonstrably need them.
- Confirm whether `minimax` is an intentional AlphaBeta alias and document it or correct the factory while preserving supported names.
- Establish a lint/type baseline and prevent new debt. Avoid mixing hundreds of typing-style edits into correctness patches.

**Acceptance**

- No feature disappears, public entry points remain usable, and effective default changes are intentional and recorded.
- Core rule modules do not acquire UI/analysis dependencies.
- Each extraction removes concrete duplication or clarifies an existing boundary; no unused abstraction is added.

## Completion and validation policy

For each patch: reproduce its failure, add a small meaningful regression, fix it, and run the affected tests. Run the complete Python and JavaScript suites at integration points. Add clean-wheel validation and a dedicated optional-RL job before release. Broaden performance checks only where a change affects hot paths, using the same fixed-work positions before and after.

The original documentation audit mapped all 29 findings to these packages. The later G01–G07 audit found incomplete producer/consumer acceptance; the final implementation record now records those repairs explicitly. The Checkers codec choice and special endgame-rule audit were completed with the bounded evidence and limits below. Broader architecture extraction is not a prerequisite for closing a correctness finding; perform it only when the stated usage/duplication checks justify it.

Track each R01–R29 as open until its acceptance evidence is recorded. Updating documentation, passing ordinary smoke games, or making a failing assertion less strict does not close a correctness finding. Save fixed seeds and small synthetic examples so future changes can be compared without long campaigns.

Implementation began with recursive exception-safe undo and Odin KEEP restoration to protect the state assumptions used by subsequent work.


## Prior implementation checkpoint — 10 September 2026

This is the prior implementation checkpoint, not current acceptance closure. G01–G07 above supersede its blanket completion claim. Each R01–R29 has an implementation record and test reference in [CODEBASE_REVIEW.md](CODEBASE_REVIEW.md#implementation-resolution--10-september-2026). Existing working-tree changes were preserved; the source snapshot used for before/after checks is `.codex_tmp/pre-implementation.zip`.

### Verification

| Check | Recorded result before this plan audit |
|---|---|
| Full Python suite, conda `game-engine`, Python 3.12.13 | **766 passed, 13 skipped**; **87.14%** coverage, above the 85% gate |
| Actual neural learning/resume | Exercised with CPU PyTorch 2.14.0 installed; no missing-RL-dependency skips |
| JavaScript suite | **49 passed**, no skips/failures |
| Installed wheel outside checkout | All six game payloads, both HTML routes, all packaged static assets, bundled defaults and invalid explicit override passed |
| Ruff correctness selection | Passed |
| Full configured Ruff comparison | **734 findings**, down from 739; no newly introduced diagnostics when matched by file/code/message |
| Mypy with Python 3.12 stub parsing | **56 existing errors in 23 files**, exactly the baseline diagnostics; no new errors |
| Checkers codec stress | 10,000 seeded boards; no collisions, out-of-range IDs or decode failures |

The 13 Python skips comprise 12 chance-bucketing cases that do not apply to deterministic Checkers/4IR/Solitaire and one existing random Schotten trace that did not reach a CLAIM action. Dedicated public-claim regression tests do run. Final local logs are `.codex_tmp/final-python.txt`, `.codex_tmp/js-final.txt`, `.codex_tmp/ruff-final.json` and `.codex_tmp/mypy-final.txt`; permanent regressions are under `tests/`.

Reproduce from the activated `game-engine` conda environment (verified Python 3.12.13):

```powershell
python -m pytest --cov=engine --cov=agents --cov=algorithms --cov=games --cov-fail-under=85 --cov-report=term -q -rs
npm test
python -m ruff check . --select E9,F63,F7,F82
python -m mypy --python-version 3.12 engine agents algorithms games
python -m pip wheel . --no-deps --no-build-isolation --wheel-dir dist
```

The mypy command reports the established baseline errors; it is not a passing check. The repository's configured Python 3.11 type-check mode also encounters Python 3.12 syntax in the locally installed NumPy stubs. Baseline and final code were compared with the same interpreter and `--python-version 3.12`. Hundreds of unrelated style/type changes are deliberately outside this correctness patch.

`tests/wheel_smoke.py` is executed after wheel installation from outside the checkout. Local verification uses isolated Python import mode, explicitly loads the installed target and asserts the imported module paths. CI uses a fresh virtual environment and `/tmp`. The wheel test checks both HTML routes, all installed static assets, six game payloads, bundled defaults and rejection of an invalid explicit override. CPU optional-RL and installed-wheel CI jobs are present in the working-tree configuration; remote CI itself was not run here.

### Compatibility and behavior

- Rules and observation version 2 apply to Checkers, Kingdomino, Odin and Schotten Totten. Checkers action codec is version 2; the other action codecs remain version 1. New strategy provenance records each game's versions alongside analysis/map/partition version 2.
- Checkers tensors now have 504 values; Schotten tensors have 1082. Kingdomino and Odin observations include their newly explicit flow/starter state. Regenerate datasets and retrain incompatible observation models. Old Schotten input shapes fail clearly instead of being silently reshaped.
- Checkers keeps 2500 action slots. Unique endpoint IDs remain when possible; distinct same-endpoint routes receive unused IDs based on the current canonical legal set. Re-encode old Checkers policy data. Stress testing used 10,000 seeded, valid-piece/parity king-heavy boards: 176 had distinct same-endpoint captures, maximum canonical legal count was 87, and all IDs were unique, in range and decodable. This sampled evidence is not a formal proof of the 2500-action bound; overflow raises an explicit error.
- Full-window chance evaluation corrects expectation values. Ordinary AlphaBeta move selection retains root pruning; full exact root scores are requested by teachers and belief aggregation. Timeout metadata distinguishes partial/selected/legal coverage and retains the last completed iteration. Fixed-depth exactness is not a solved-game guarantee.
- Dataset partitions use `canonical_positions.v2`. Both CLI split modes group identical observations and 4IR reflections. Promotion requires verified training/validation corpus separation and checkpoint training lineage; legacy or unverified self-play/resume lineage cannot be certified just by setting metadata flags.
- New campaigns persist source/weights/budgets, per-run seed partitions, planned interventions and evidence policy. Resume/merge guards are implemented; parent-wide intervention scheduling, reader/replay compatibility, confirmation finalization and exact policy metadata remain open under G02–G05. Archived source files were preserved, but current filtered reads can recompute analysis in memory; do not treat that as historical-semantics validation.
- Analysis averages independent seed blocks within equally weighted model/profile strata. Degenerate or insufficient evidence has null intervals/p-values. Paired sign-flip inference states its symmetric-contrast assumption; numeric correlations remain descriptive without invented p-values. Current qualification checks practical effect, minimum blocks and required model/profile strata, but lacks the finalization/version guards in G03. Main maps exclude and count incomplete pairs and unclean matches; secondary consumers and claim counts still require G05.
- Browser ownership is a per-session capability returned on creation and sent on reconnect. It is held in browser memory. Spectators cannot act or see private hands/actions; AI work belongs to the session and is invalidated by undo/removal/expiry/shutdown. No persistent account system was added.
- Installed UI assets/defaults are package data. Local `configs` retain precedence over bundled defaults; a custom explicit directory must resolve valid configuration. Saves still target the configured writable output directory.
- Generic self-play remains available as a collection/demo command, without a false model-training claim. Actual 4IR learning/resume remains implemented and tested. The legacy `minimax` factory name now creates Minimax; Solitaire's shared default depth is consistently 2.

### Simplicity and bounded checks

The public `Game` facade and existing engine/agents/games/interface/strategy/RL layers remain. Shared code was added only for demonstrated repeated behavior: canonical dataset partitions, clustered statistics, seed planning and intervention completeness checks. No rule DSL, plugin framework, event bus, new service architecture or protocol hierarchy was added. Moving orchestration out of `engine.parallel`, extracting more policies and reorganizing reward utilities remain optional future cleanup, with no unresolved reviewed defect depending on them.

A fixed-work before/after probe checked ordinary AlphaBeta at depth 4: empty 4IR retained column 3 and the same value (median 25.20 ms before, 23.36 ms after over ten searches); the synthetic chance tree changed from the incorrect chance choice/value 0.6 to the correct safe choice/value 0.4 (median 0.091 ms before, 0.057 ms after over 300 searches). These are local smoke measurements, not general performance guarantees; exact chance evaluation can cost more on larger stochastic trees. No broad optimization was added to offset required correctness work.

Paid LLM APIs, remote deployments, long strength tournaments and exhaustive browser/rule-state exploration were not performed. The recorded checks validate the cases exercised at that checkpoint. They do not close G01–G07; the plan remains open until their stated acceptance evidence is recorded.


## Plan rectification record — 10 September 2026

This pass changed documentation only. It checked the plan against implementation and permanent tests, corrected the overly broad completion statement, and reopened the seven follow-ups above without undoing validated fixes. `CODEBASE_REVIEW.md` has matching status annotations. The historical 766-pass/49-pass full-suite record was checked against its saved logs; those full suites were not rerun for these documentation edits.

Fresh verification used `python` (Python 3.12.13): **29 focused tests passed** across `test_remediation_statistics.py`, `test_remediation_search.py` and `test_remediation_data.py`. Separate synthetic probes reproduced the 160/40 count mismatch, running/legacy robust claim, accepted unsupported training versions, shard-dependent interventions and non-finite sign-flip result. These are failures outside the currently passing fixtures, not evidence of fixes. The concrete inputs/results are described under G01/G03/G04/G05 and saved locally in `.codex_tmp/plan-rectification-probes.json`; focused-test output is `.codex_tmp/plan-audit-tests.txt`.

The plan now distinguishes implemented behavior, reproduced defects, source-traced gaps and missing acceptance evidence. No application feature, production source, dependency, test assertion or deployment configuration was changed in this documentation pass.

## Final implementation record — 11 September 2026

G01–G07 are implemented. This record supersedes the open statuses in the dated checkpoints above. Changes preserve the six games and existing interfaces; they enforce the reviewed correctness contracts within the existing modules.

| Follow-up | Implemented behavior | Permanent evidence |
|---|---|---|
| G01 | Learners validate game, rules, observation and action-codec identity before constructing models or writing outputs. Checkpoint inference and resume validate the same schema. Known legacy 4IR data/checkpoints remain usable but unverified and cannot qualify for promotion; Schotten data needs current semantics. | `tests/test_followup_acceptance.py`, `tests/test_remediation_data.py`, `tests/test_four_in_a_row_rl.py`, `tests/test_rl_course.py` |
| G02 | Current inference, comparison and replay require supported versions. Historical cached JSON, metadata and raw events remain inspectable; archived robust labels become explicitly unverified/exploratory on display. Missing JSON does not trigger current inference on historical artifacts. Reads/refusals preserve artifact bytes. | Historical catalog/API, missing-JSON, comparison and replay regressions in `tests/test_followup_acceptance.py` |
| G03 | Runner finalization checks the stored collection schedule, persists discovery specifications and confirmation results, then marks completion. Reads reuse stored claims. Running/failed/partial or filtered views cannot newly qualify robust claims. Missing planned treatments remain non-rejections in the test family. | Public runner/catalog positive and negative fixtures plus multiplicity regression in `tests/test_followup_acceptance.py`; `tests/test_remediation_statistics.py` |
| G04 | One parent seed/holdout/intervention/arm plan is partitioned across shards. Exact parallel budgets reject adaptive precision requests before work starts; serial exploratory precision stopping remains supported. | One/two/four-shard invariant plans for 4IR, Checkers, three-player Kingdomino and four-player Odin in `tests/test_followup_acceptance.py`; budget, merge and coverage tests in `tests/test_strategy.py` |
| G05 | Claims count independent seeds. Opening/precision consumers use seed grouping and complete planned arms. Estimators reject non-finite inputs before inference. Metadata records bootstrap 500, initiative bootstrap 1000, sign-flip 2000, seeds and multiplicity policy. Obsolete duplicate causal computation was removed. | Finite-input, independent-count, incomplete-arm, precision and frozen-family fixtures in the follow-up/statistics/strategy suites |
| G06 | API filters include player count; selected model/profile/phase/player scope applies to returned evidence. Atlas labels the full campaign overview or exploratory selection, scopes exports, discards stale responses and clears evidence/disables exports after failed requests. | Actual filtered API fixture in `tests/test_followup_acceptance.py`; summary/export/failure/stale-response fixtures in `tests/js/test_strategy_atlas.js` |
| G07 | Added unequal/reordered chance, deeper-iteration timeout, terminal/strict-JSON and selected-root consumer tests; same-path/partial-overlap data tests; reproducible codec stress and installed configuration/resource checks. | `tests/test_remediation_search.py`, `tests/test_remediation_data.py`, `tests/checkers_codec_stress.py`, `tests/wheel_smoke.py` |

The positive confirmation fixture supplies controlled match outcomes through the real planning/storage/finalization path; it verifies inference contracts, not agent strength. The API scope fixture uses seeded random agents under distinct model labels to isolate filtering behavior; separate suites exercise actual agents.

Current analysis and campaign partition versions are **3**, map coordinates **2**. RL canonical position partitioning separately remains **`canonical_positions.v2`**. These identifiers describe different contracts. Historical results are preserved and do not acquire current semantics through matching array dimensions or version equality between two unsupported artifacts.

Useful documentation was updated in [README.md](../../../README.md), [ARCHITECTURE.md](../../../ARCHITECTURE.md), [INTERFACE.md](../../../INTERFACE.md), [STRATEGY.md](../../../STRATEGY.md), [RL.md](../../../RL.md), [MINIMAX.md](../../../MINIMAX.md), [GAME_THEORY.md](../../../GAME_THEORY.md) and [CHANGELOG.md](../../../CHANGELOG.md). Existing framework/game/rules/UI/analysis ownership remains; no new service, scheduler abstraction, rules language or protocol hierarchy was introduced. The optional architecture extractions remain deferred because no reviewed fix requires them.

### Final validation

All Python checks use `python`, Python **3.12.13**, with actual CPU PyTorch **2.14.0**.

| Check | Final result |
|---|---|
| Full Python suite with the CI coverage gate | **796 passed, 13 skipped; 87.16% coverage**, above the 85% gate |
| JavaScript suite | **52 passed**, no failures or skips |
| Unsupported resume regression plus actual 4IR learning/resume suite | **9 passed** |
| Final follow-up acceptance suite after optional-dependency guard | **23 passed**; simulated absent PyTorch correctly skips all four RL-only cases |
| Final wheel build, isolated target install and outside-checkout smoke | Passed, including both routes, six games, expected assets and configuration matrix |
| Whitespace check | `git -c core.whitespace=cr-at-eol diff --check` passed |

The 13 full-suite skips are 12 deterministic-game chance cases and one seeded Schotten trace that did not reach CLAIM. There are no missing-PyTorch skips in this run. RL-only acceptance tests explicitly skip when that optional dependency is absent; CI also has an actual CPU learning job. Logs are retained locally in `.codex_tmp/final-full-coverage.txt`, `followup-js.txt`, `final-resume-tests.txt`, `final-followup-tests.txt`, `final-no-torch-tests.txt` and `final-wheel-smoke.txt`. All 95 local links across the updated documentation resolve; all 364 files in the pre-follow-up source snapshot remain present.

The full configured Ruff result is **733 findings**, down from the original **739**, with no new `(file, code, message)` findings. Mypy for `engine agents algorithms games` with `--python-version 3.12` retains the original **56 errors in 23 files**, with no new error messages. This existing static debt is not described as a clean lint/type result. Correctness-only Ruff checks pass.

The permanent Checkers stress command `python -m tests.checkers_codec_stress` uses seed **20260911** and 10,000 king-heavy legal-piece/parity boards: **84** same-endpoint positions, at most **74** canonical legal moves, and no duplicate/out-of-range/undecodable IDs. This is reproducible bounded evidence, not an exhaustive state-space proof.

Installed-wheel validation runs outside the checkout and checks imports originate in the installed target, both UI routes, all expected static assets, strict-JSON payloads for six games, bundled defaults, local and explicit configuration precedence, and missing/malformed overrides. It does not claim a complete browser playthrough. Paid LLM APIs, remote CI/deployment, exhaustive rules exploration and long strength tournaments were not performed.
