> Historical snapshot preserved on 28 September 2026. Dates, metrics, commands and worktree status below describe earlier work, not current instructions. Start with the [documentation index](../../README.md).

# Game engine codebase review

Reviewed 6 September 2026. Branch `dev`; HEAD `21c9a23`, including the existing modified files and untracked Checkers and strategy-analysis work.

Follow-up reviewed 9 September 2026 on the same HEAD and current working tree. The earlier targeted probes still reproduce their failures. Five additional findings, R25–R29, and extensions from the subsequent plan audits are recorded below. The implementation sequence is in [REMEDIATION_PLAN.md](REMEDIATION_PLAN.md). That review was the pre-implementation baseline. The implementation record and later reopened-acceptance audit below supersede its original status; the finding descriptions are retained as historical evidence.

## Assessment

**Current status, 11 September 2026:** the reviewed implementation and seven reopened follow-ups are complete with the bounded regression evidence in the final resolution below and [REMEDIATION_PLAN.md](REMEDIATION_PLAN.md). The dated review, implementation and audit sections retain their historical findings; they are not a list of currently unresolved defects. Optional architecture cleanup remains deferred.

The project has a useful foundation: a common game interface, reversible moves, separate agents, explicit chance handling, observation/determinization support, game-specific view adapters, and substantial tests. A wholesale rewrite would be counterproductive.

The main weakness is that several important contracts are described but not consistently enforced: searches must restore their input, state keys must identify equivalent future behavior, observations must preserve hidden information, and statistical confidence must reflect independent evidence. At review time, violations affected live games, search choices, training labels, and strategic conclusions. The fixes and regression evidence are recorded below; historical campaign results do not acquire the corrected semantics automatically.

I interpreted “gold numbers” as magic numbers and hardcoded values. The review itself did not change production code or existing tests; implementation followed after authorization. Recommendations below preserve the feature surface; where implemented rules conflict with published rules, preserve any intentional variant explicitly rather than silently redefining it during refactoring.

## Original review scope and validation

Repository-wide structure and static checks covered the framework, agents, search and evolutionary algorithms, six registered games, rules and evaluation modules, CLI/parallel execution, web sessions/adapters/JavaScript, experiments, strategy analysis, RL/data preparation, optional LLM integration, configuration, packaging, documentation, and CI. Manual tracing concentrated on state transitions, search correctness, information boundaries, and evidence generation. Generated artifacts, dependencies, and historical outputs were not treated as maintained application source.

| Check | Result |
|---|---|
| Python suite, existing `game-engine` Conda environment | **700 passed, 15 skipped** |
| JavaScript tests, `node --test "tests/js/test_*.js"` | **47 passed** |
| Ruff, configured repository checks | **739 findings**, predominantly typing modernization/import style; not 739 functional bugs |
| Mypy, `engine agents algorithms games` | **56 errors** |
| Targeted synthetic correctness probes | Reproduced the failures identified as “reproduced” below |
| Six seeded game traces, apply/undo and action-code checks | 322 apply/undo attempts; found Odin and Kingdomino restoration failures; other four games passed the sampled traces |
| Wheel built from an isolated source copy, without downloading dependencies | Build succeeded; **no `interface/static`, `interface/templates`, or bundled configuration files** in the wheel |

At the original review checkpoint PyTorch was unavailable, so neural training was not executed. It was subsequently installed and actual learning/resume tests were run during implementation. I did not exercise paid LLM APIs, run long tournaments, or conduct a full browser playthrough of every game. Passing tests and sampled traces do not establish rulebook conformance or exhaustive correctness.

Local reproduction material: `.codex_tmp/review_probes.py`, `.codex_tmp/review-probe-results.jsonl`, `.codex_tmp/review_contracts.py` and `.codex_tmp/review_packaging.py`. These ignored scratch files are not distributed with the repository; the findings and results are recorded below.

## Findings requiring priority attention

Priority P1 means correct before relying on the affected gameplay or analysis. P2 means a material defect to address after immediate correctness failures. Reproduction labels distinguish executed probes from source tracing.

### R01 — P1: A search timeout can corrupt the live board

Location: [recursive AlphaBeta](../../../algorithms/minimax/search.py), [root cleanup](../../../algorithms/minimax/search.py).

Recursive search applies a move, calls another search function, then undoes the move without `try/finally`. A nested `_SearchTimeout` skips those undos. The root's `finally` only reverses its own token, leaving deeper moves behind. The same exception-safety pattern needs auditing in single-player, MaxN, minimax, and chance recursion.

**Reproduced:** expire the fourth deadline check while searching an empty 4-in-a-row board. The search returns `timed_out=True` but leaves two discs in the board, including floating discs. UI search receives the session's live state, making this an authoritative-state defect.

**Recommendation:** make every apply/undo pair exception-safe; also search a snapshot at asynchronous application boundaries. Regression tests should inject cancellation at several recursion depths and compare complete state and legal actions afterward.

**Plan-audit extension (R01/R03):** expiration before the first completed root action leaves `best_value=-inf` while selecting a legal fallback. Correct undo alone therefore does not make the result safe for datasets or JSON. Define finite-or-null values, truthful partial-root coverage, and retention of the last complete iterative-deepening result. Exact-score consumers must not fabricate missing action values. Bound status, finite-depth completion, and search approximations are separate properties.

### R02 — P1: AlphaBeta chance search averages bounds as exact values

Location: [chance callback](../../../algorithms/minimax/search.py), [chance evaluation](../../../algorithms/minimax/search.py).

Each chance outcome receives the parent's unchanged alpha/beta window. A child can return a pruned bound, which the expectation calculation then treats as an exact outcome value. The outer Star1-style remainder bound does not make that child value exact.

**Reproduced:** one root action has utility `0.4`; another has two equally likely minimizing continuations, with exact values `-1` and `0.9`. Its true expectation is `-0.05`. Minimax chooses the safe action; AlphaBeta reports `0.6` for the chance action and chooses it.

**Recommendation:** first establish correctness with full-window searches for chance children, or implement and verify properly transformed child windows and explicit bounds. Compare exact AlphaBeta and expectiminimax on small generated stochastic trees.

### R03 — P1: Per-action AlphaBeta scores expose bounds without labeling them

Location: [root score construction](../../../algorithms/minimax/search.py), [belief aggregation](../../../agents/belief_alphabeta_agent.py), [training target consumption](../../../rl/search_data.py).

Even without chance nodes, sharing root alpha across actions means a losing action's score may only be an upper bound. `ActionScore.value` records it without a bound type. Belief AlphaBeta averages these scores across worlds, and search-data generation uses them as target values.

**Reproduced:** after a root action scores `0.4`, an alternative minimizing subtree with leaves `0.3` and `-1` is published as `0.3`; its exact value is `-1`. The selected deterministic root move can still be correct while downstream aggregation and policy targets are wrong.

**Recommendation:** distinguish exact/lower/upper values in the result contract. Consumers requiring comparable action values must request full-window root scores or re-search bounded results.

### R04 — P1: Odin KEEP undo leaves the wrong player active

Location: [KEEP application](../../../games/odin/state.py), [undo dispatch](../../../games/odin/state.py).

KEEP advances the player, but its undo restores the cards and phase without restoring `current_player`.

**Reproduced:** player 0 applies KEEP and undoes it; player 1 remains current. This also fails on a normal seeded gameplay trace, not just a constructed state. Search explores subsequent branches from the wrong actor and UI undo restores the wrong turn.

**Recommendation:** restore all actor/phase fields in the token and make action round-trip invariants a shared test across every phase of each game.

### R05 — P1: Web payloads reveal hidden cards

Location: [full state message](../../../interface/game_session.py), [move recording](../../../interface/game_session.py), [Odin deal labels](../../../interface/adapters/odin_view.py), [Schotten draw labels](../../../interface/adapters/schotten_totten_view.py).

Only `render_data` is viewer-specific. `legal_actions` and `action_schema` describe the current actor even when the viewer is another player. **Reproduced:** viewer 0 receives player 1's actual Odin card values and colors in legal actions.

Separately, chance records include labels such as `Deal 5P` and `Draw 9B`. Both live action logs and replay history serialize those labels without viewer filtering. Those private draw identities can reveal hands as play proceeds.

**Recommendation:** apply information visibility to the entire outbound message, including action options, schemas, history, and chance events. Add tests that change only an opponent's hidden hand and compare everything visible to the viewer.

### R06 — P1: International Checkers generates illegal capture continuations

Location: [recursive captures](../../../games/checkers/game.py).

Captured pieces are removed while enumerating the sequence. International draughts requires their removal after the complete capture, so previously captured pieces must continue blocking traversal. See [FMJD rules, article 4.11](https://www.fmjd.org/docs/Annex_1.pdf).

**Reproduced:** a king at `(5,4)` with enemies at `(4,3)` and `(6,5)` receives a two-capture path that reverses through the first removed victim. Correct blocking permits only a single capture in this position. Mandatory maximum capture then makes the invalid double capture compulsory in the implementation.

**Recommendation:** retain captured pieces as blockers and separately track which victims have already been taken. Verify king reversals, repeated squares, and maximum-capture selection against independent examples.

### R07 — P1: Odin opening and immediate-win rules are too permissive

Location: [opening plays](../../../games/odin/cards.py), [trick-start win check](../../../games/odin/state.py).

At an empty table, the generator allows arbitrary same-color/value subsets of multiple cards. The published opening is one card, with the special ability to finish by playing the entire qualifying hand. The automatic win check also scans all players instead of the player entitled to lead. See the [publisher's Odin rules, English page](https://helvetiq.com/media/hexaattachment/products/attachments/Odin_Rules_EN_DE_FR_ES_IT_NL_compressed.pdf).

**Reproduced:** hand `[(1,0),(2,0),(3,1)]` permits a two-card opener; a qualifying player 0 hand can end the game while player 1 is the leader. These change legal actions and winners.

**Recommendation:** scope the opening exception to the leader's entire hand. Also reconcile next-hand starter rotation in `_start_dealing` with the rulebook; it currently does not track the previous hand's starter separately.

### R08 — P1: Kingdomino's phase order changes the game being analyzed

Location: [draft completion](../../../games/kingdomino/state.py), [placement advancement](../../../games/kingdomino/state.py).

The implementation has everyone select, then everyone place, then draws the next row. Standard play reveals the next row before placement; each king places its previous domino and immediately chooses from that next row before the following king acts. See [Blue Orange's Kingdomino rules](https://www.blueorangegames.com/webroot/img/games/rules/cfa0f38157341a002eab1100aab478ea-Kingdomino-Rules-US-2nd-Edition.pdf).

**Reproduced:** after the first placement, control passes to the next placer with no new selectable row and no future tiles drawn. This changes available information, draft timing, and the interpretation of initiative/opening studies.

**Recommendation:** define the supported ruleset explicitly, then express the standard king turn as place-and-select with both rows represented. If the existing sequence is intentional, retain it under an explicit variant identifier and separate its analysis results.

### R09 — P1: Schotten Totten ties always favor player 0

Location: [Frontier.winner](../../../games/schotten_totten/state.py).

Equal formation rank and sum return player 0, because completion order is not represented. The first player to complete the formation wins an otherwise equal comparison. See [IELLO rules, formation comparison](https://iellogames.com/wp-content/uploads/2016/08/schottentotten_rulebook_EN_light.pdf).

**Reproduced:** player 1 completes `7,8,9` blue first and player 0 completes `7,8,9` red second; `winner()` returns 0. This introduces seat bias directly into game outcomes and initiative analysis.

**Recommendation:** record completion order and include it in copy, undo, and state-key behavior. Test both completion orders with identical formation strength.

### R10 — P1: Schotten early-claim proofs use private hand information

Location: [claim legality](../../../games/schotten_totten/state.py), [unrevealed mask](../../../games/schotten_totten/state.py).

The pool used for proof removes the claimant's own hand. That is useful for belief sampling, but official claims must be justified using played cards; cards in one's hand cannot support the proof. See [IELLO rules, claiming a stone](https://iellogames.com/wp-content/uploads/2016/08/schottentotten_rulebook_EN_light.pdf).

**Reproduced:** the claimant has red `6,7,8`, the opponent has blue `7,8`, and blue `9` is in the claimant's hand. The implementation permits the claim, although publicly unplayed blue `9` defeats the proof.

**Recommendation:** use separate pools for public rule proofs and actor-conditioned inference. Share their low-level bitmask construction, not their visibility semantics.

### R11 — P1: Pooled strategy uncertainty can become falsely certain

Location: [strategy maps](../../../strategy/analysis.py), [causal pooling](../../../strategy/analysis.py), [p-value conversion](../../../strategy/statistics.py).

For multiple models, pooling computes an interval over model means and discards within-model block uncertainty. In observed maps, repeated decisions also contribute repeated copies of a match's terminal reward to ordinary confidence calculations. Decisions sharing an outcome are not independent matches.

**Reproduced:** two models each have block effects `[-1,1,1]` and individual intervals `[-1,1]`. Pooling reports effect `0.3333`, interval `[0.3333,0.3333]`, p-value `0`, and `significant_fdr=True`. Agreement of noisy estimates has been mistaken for certainty.

**Recommendation:** resample independent match/seed blocks within model/profile strata, preserving pairing across strata where applicable, and pool inside each bootstrap replicate. The existing match-cluster correlation implementation is a useful local precedent. Report independent block counts alongside decision counts.

**Plan-audit extension:** thirty independent block effects of `1` produce a bootstrap interval `[1,1]`; `normal_p_value(1,1,1)` returns `0`, and the runner's `_ci_is_precise([1] * 30, 0.01)` accepts precision. Resampling identical empirical outcomes cannot establish population certainty. Empty/singleton samples also receive artificial zero-width intervals. Initially keep an estimate only where defined and report inference unavailable for these cases unless a justified bounded-outcome interval is used; empty evidence has no point estimate. Never qualify significance, precision stopping, or robustness solely from zero empirical variance. The normal conversion also assumes a normal 95% interval and is not justified for arbitrary percentile intervals.

The same pooling defect remains in [strategy-family evidence](../../../strategy/analysis.py): it averages decision rewards and calls `mean_ci` on model means. Fixing only maps would leave another evidence path incorrect. Audit all estimate producers, FDR, [precision stopping](../../../strategy/runner.py), claim qualification, and report/UI consumers together; preserve unavailable inference through serialization.

### R12 — P1: “Robust” claims lack independent confirmation

Location: [initiative claim logic](../../../strategy/analysis.py).

`all(...)` over an empty holdout collection evaluates to true. Combined with no minimum independent sample threshold in this claim path, matching directions across two families and profiles can pass the robust gate using almost no evidence.

**Reproduced:** two winning observational matches, one per model/profile, with `holdout=False` for both produce status `robust` and sample size 2.

**Recommendation:** require nonempty eligible holdout evidence, sufficient independent blocks, and explicit discovery/confirmation separation. Missing evidence should remain missing rather than count as agreement.

**Plan-audit extension, reproduced:** `_claims` includes holdout matches in the estimate used to discover the initiative claim. For each of `alphabeta@fast` and `heuristic@tournament`, give 10 discovery blocks seat effects `-1` and 30 holdout blocks effects `+1`. The current result is pooled effect `+0.5` with status `robust`, even though holdout reverses discovery. Freeze claims, direction, treatments, practical thresholds, required coverage, and confirmation tests without consulting holdout; report independent confirmation separately. Changing only holdout must not change discovery.

Source tracing also shows that family/profile counts test their separate unions, so two models tested only at different budgets satisfy the coverage gate. Holdout agreement checks only the strata present. Require adequate evidence for the declared model/profile comparisons at common profiles, with matching confirmation coverage. Retain narrower exploratory statements where broader coverage is absent.

Repeated precision checks in the runner inspect ordinary intervals while accumulating data. Merely guaranteeing some holdout rows exist would leave adaptive confirmation stopping unspecified. The simple plan is to preserve adaptive stopping for discovery, reserve disjoint confirmation blocks before sharding, and evaluate frozen confirmation once at its prespecified budget. No sequential-inference framework is required.

### R13 — P1: Restored 4-in-a-row states generate inconsistent tactical labels

Location: [state reconstruction](../../../rl/four_in_a_row_data.py), [winning-column detection](../../../games/four_in_a_row/game.py).

`state_from_planes` creates an empty state and directly edits its grid, leaving cached masks/heights stale. Winning-column detection reads the player mask before a later `drop_row` call triggers repair. Its first result can therefore differ from its second result on the same board.

**Reproduced:** reconstruct the board after columns `0,6,1,6,2,5`. The first immediate-win query returns no winning column; the second returns column 3. Tactical overrides and oversampling can consequently mislabel training examples.

**Recommendation:** construct a fully synchronized state at the conversion boundary. Make all cache-reading APIs safe, rather than relying on one query to incidentally repair another's input.

## Further material defects

### R14 — P2: Checkers draws trigger after ordinary man moves

Location: [non-progress counter](../../../games/checkers/game.py).

The counter resets for captures or promotion, but not ordinary man movement. The 25-move-per-player rule requires a sequence with only kings moving and no capture. **Reproduced:** starting at 49 plies, a normal opening man move reaches 50 and ends the game as a draw. See [FMJD rules, article 6.2](https://www.fmjd.org/docs/Annex_1.pdf). Reset on every man move; separately assess the special material-dependent draw rules before claiming complete international-rule coverage.

### R15 — P2: Checkers state keys omit relevant repetition history

Location: [state_key](../../../games/checkers/game.py).

Only the current position's repetition count is represented, not counts for other previously visited positions. **Reproduced:** two states have identical keys; after the same legal move, one is terminal by repetition and the other is not. Transposition tables or reused trees may transfer a value between inequivalent histories. Include a sufficient history fingerprint or restrict reuse where repetition history can matter. Solitaire's exact-history key already illustrates this distinction.

### R16 — P2: Kingdomino chance undo changes deck ordering

Location: [DRAW_TILE undo](../../../games/kingdomino/state.py).

Applying a draw removes an arbitrary tile; undo appends it to the end rather than restoring its index. Completing a row also reconstructs prior drawn tiles from sorted draft slots. **Reproduced:** a normal seed-4 trace changes `state_key` after apply/undo of a DRAW_TILE action. The tile set is retained, but ordered state, index-based seeded sampling, and reuse behavior are not restored. Save the original index and prior pending-draw state, or consistently model the distribution as unordered with canonical sampling.

### R17 — P2: Training/validation splitting can leak identical positions

Location: [raw example split](../../../rl/four_in_a_row_cnn.py), [example hash](../../../rl/four_in_a_row_cnn.py).

Hash-based grouping is undone by the fallback that moves one example to an empty partition. **Reproduced:** two identical examples produce one training and one identical validation example. The hash also does not canonicalize reflections, allowing equivalent mirrored positions to straddle partitions before mirror augmentation. Split canonical position groups and keep degenerate datasets explicitly unsplittable instead of manufacturing a validation set.

### R18 — P2: Default intervention scheduling produces no causal holdout

Location: [configuration schedule](../../../strategy/runner.py).

Source tracing: by default, interventions occupy the first roughly 20% of game indexes, while holdout occupies the final 25%. With 100 games, intervention blocks are 0–19 and holdout indexes are 75–99. No intervention is a holdout, although opening-claim confirmation expects holdout causal evidence. Allocate independent discovery and holdout intervention blocks explicitly, including in sharded campaigns and early-stopping plans.

### R19 — P2: Resuming a strategy run can mix different implementations

Location: [resume validation](../../../strategy/runner.py), [source fingerprint](../../../strategy/runner.py).

Source tracing: resume compares the experiment specification but not the stored source fingerprint against current code. Its fingerprint also omits external heuristic configuration files loaded from `configs`. A resumed run can combine outcomes generated by different rules or weights under the original provenance. Verify code, resolved weights, effective budgets, and schema compatibility before appending; otherwise create a new linked run. Artifact checksums establish file integrity, not experimental equivalence.

### R20 — P2: Parallel strategy planning fails for multiple models

Location: [shard planning](../../../strategy/sharding.py).

The budget calculation assumes one lineup, while `execution_plan` multiplies by all model lineups. **Reproduced:** two models and an eight-game target raise `AssertionError('shard plan produced 32 matches instead of 8')`. Planning also replaces requested comparison profiles with an empty tuple. Allocate the budget across actual configurations, and preserve requested comparisons or reject unsupported combinations explicitly before planning work.

### R21 — P2: UI undo leaves a human-versus-AI game waiting on the AI

Location: [undo_last](../../../interface/game_session.py), [undo handler](../../../interface/server.py).

**Reproduced:** human moves, AI replies, user undoes once. The state now belongs to the AI. The handler sends a snapshot without advancing the game, and the human cannot move. Define undo as returning to the prior human decision, including intervening chance/AI steps, or deliberately resume an AI turn. Test the complete interaction rather than only token reversal.

### R22 — P2: Session mutation is not isolated from asynchronous readers

Location: [executor search](../../../interface/game_session.py), [WebSocket/session handlers](../../../interface/server.py).

Source tracing: agent search runs in a thread on shared session state; another connection can read or undo that session without a session-level lock or revision check. Reversible search temporarily exposes hypothetical positions even when it finishes correctly. Session progression also depends on callbacks to the initiating socket, so disconnects can interrupt advancement; subscribing only sends state rather than establishing an independent session runner.

Use one mutation owner per session, search cloned snapshots, and validate the session revision before accepting results. Keep game progression independent of an individual transport connection. Cancelling an awaiter does not guarantee its running executor thread stops: track the worker until completion and retain exclusive ownership of its mutable agent. Do not reset/reuse that agent during the obsolete search; discard its result after a revision change. Cover queued/running work and observed exceptions during shutdown. A controllable blocking-agent regression is required; this review did not run a multiclient stress test.

### R23 — P2: Built distributions omit required UI assets

Location: [package discovery](../../../pyproject.toml), [UI resource paths](../../../interface/server.py).

**Reproduced by building a wheel:** package discovery includes Python modules but no static assets/templates. The installed server expects those directories and cannot provide its UI from that wheel. Configuration files are also absent; cwd-relative configuration loading can silently differ outside the checkout. Declare package resources, distinguish bundled defaults from user overrides, and smoke-test an installed wheel from a directory outside the repository. Editable-install CI does not catch this.

### R24 — P2: The generic RL training CLI reports success without training

Location: [non-4IR training branch](../../../cli/train_rl.py).

Source tracing: non-4IR games use `RandomAgent` and a placeholder `train_fn` returning loss zero, then print “Training complete.” The generic self-play scaffold also stores `None` for states and selects chance outcomes uniformly by index rather than by their declared probabilities. Preserve the scaffold as an explicitly named demonstration; unsupported training should not claim to produce a trained policy. Separately, build the 4IR `--resume` path with `Path` instead of Windows-only backslashes.

## Architecture review

| Area | Current strengths | Main issue | Feature-preserving direction |
|---|---|---|---|
| Game framework | Common rules API, reversible actions, explicit chance and observation hooks | `Game` combines roughly 60 methods spanning rules, search policy, evaluation, serialization, and learning | Keep the facade; introduce small internal protocols for rules, observations, action encoding, and search guidance where consumers benefit |
| Game logic and rules | Per-game modules and several separate scoring/evaluation files | State classes own phases and scoring triggers while game classes also own tactical search and policy; mutation invariants vary | Keep one authoritative transition path per game; isolate heuristics and pruning from legal-move generation; explicitly version rulesets |
| Search and agents | Shared search results, configurable action policies, deterministic-world wrappers | Exact values, bounds, sampled estimates, and search-specific restrictions are too easy to confuse | Make result semantics and effective search settings explicit; enforce read-only search behavior at public boundaries |
| Execution | Environment and match runner already centralize much experiment behavior | UI and RL have separate stepping paths; `engine.parallel` reaches into concrete agents/games and `experiments.match_runner` | Reuse a small step helper only where callers demonstrably share semantics; retain the existing outer loops and avoid a new universal controller |
| Game UI | Useful adapter/renderer boundary; common shell and action picker | Visibility is applied to board rendering rather than the complete view; sessions lack a mutation owner | Produce one viewer-specific message model and give sessions explicit lifecycle/revision ownership |
| Experiments and analysis | Paired seeds, observer events, run stores, integrity manifests, and evidence labels | Pooling, holdout eligibility, and provenance validation do not consistently enforce their intended semantics | Separate estimators from evidence qualification and presentation; test claims using adversarial synthetic datasets |
| RL | Practical specialized 4IR path and reusable search-data representation | Restored-state invariants and dataset partition contracts are weak; generic training is scaffolding | Keep 4IR specialization; validate conversion boundaries and disclose supported training paths precisely |
| Configuration and packaging | Named profiles, model catalog, registry, versioned weight files | Effective settings are split among catalogs, game hooks, global defaults, cwd-relative JSON, and UI options | Resolve one concrete configuration per run and save it; package defaults as resources |

Intended import direction; arrows point from a consumer to its dependency. Boxes describe responsibilities, not required new packages:

```mermaid
flowchart TD
    Apps[CLI, UI, experiment and training orchestration] --> Rules[Game implementations]
    Apps --> Agents[Agents and search]
    Rules --> Core[Core rules and observation contracts]
    Agents --> Core
    Apps --> Events[Match events and resolved run configuration]
    Apps --> Analysis[Estimators and evidence qualification]
    Apps --> Reports[Reports and analysis UI]
    Analysis --> Events
    Reports --> Analysis
```

This can be approached incrementally. The current `engine.parallel` → `experiments.match_runner` dependency is the clearest layering inversion; moving orchestration out of the core can retain compatibility imports. Games importing `algorithms.constants.heuristic_to_reward` is another small inversion: the reward-domain conversion belongs in a lower shared module.

### Over-engineering and unnecessary complexity

1. **Reduce responsibilities before adding abstractions.** Consider extracting policy sections from `games/solitaire/game.py` or estimation/claim qualification from `strategy/analysis.py` only when the change improves a demonstrated maintenance boundary. File length alone does not justify extraction. Avoid introducing a plugin framework, service container, or generic rules DSL for six local games.
2. **Consolidate registration metadata carefully.** `games.registry` already improves construction. UI adapters, strategy adapters, model factories, and game-specific defaults still require coordinated edits. Reuse stable descriptor data and add registration consistency checks; do not force UI dependencies into the core registry.
3. **Retain useful performance mechanisms.** Bitboards, apply/undo, cached scoring, explicit action pruning, and determinization serve real workloads. Their problem is insufficient correctness boundaries, not their existence. Compare optimized operations with straightforward reference behavior on small states before tuning further.
4. **Remove compatibility scaffolding only with a usage audit.** Constant-valued catalog properties and stale refactor commentary increase noise. `engine.parallel.AgentFactory('minimax')` actually constructs `AlphaBetaAgent`; either document an intentional alias or make the name truthful. Do not silently remove public keys.
5. **Share only mechanics with matching semantics.** Extract a legality or chance-sampling helper when at least two callers need the same behavior. Keep session revision ownership local to the UI and preserve the separate web, self-play, and tournament orchestrators. A universal stepping controller is not required.

### Analysis UI concerns

In [analysis filters](../../../interface/static/analysis.js), selecting an aggregate subset recalculates its point estimate from model means while retaining the pooled row's other metadata. The phase filter affects individual observed rows but is ignored by the pooled observed path. Loading another run rebuilds filter controls without resetting the corresponding `model`, `profile`, and `phase` fields. This can make the visible controls disagree with the effective selection.

The charts and spatial maps also generally omit confidence intervals and independent sample counts despite asking readers to interpret uncertainty. Return complete estimates for each supported filter combination, show the evidence supporting each cell/bar, and disable unsupported filters. These are presentation and interaction defects separate from the estimator failures above.

## Magic numbers and hardcoded policy

Most literal numbers are not defects by themselves. Board dimensions, card ranks, player indexes, and mathematical identities are legitimate local rules. Focus cleanup on duplicated policy, unexplained thresholds, and numeric inputs whose semantics are misleading.

| Example | Assessment | Recommended treatment |
|---|---|---|
| Solitaire AlphaBeta depth: global mapping `3`, game recommendation `2` | Duplicated defaults have already drifted | Choose one authoritative recommendation and test effective configuration resolution |
| `FAST_SEARCH_TIME_LIMIT_SEC = 0.025` | Already named, but changes the meaning of a nominal iteration budget | Record whether time or iterations actually govern a run; timed MCTS ignores the iteration cap except where it affects adaptive stopping |
| Strategy practical-effect threshold `0.03` | Duplicated in question metadata and claim logic | Pass the question's declared threshold to qualification rather than embedding it again |
| Bootstrap counts `500`, `1000`, `2000`; seed offsets; minimum sample gates | Experimental policy scattered among functions | Put them in a small analysis configuration saved with the run; document independent sampling units |
| `mean_ci(confidence=...)` uses 90% for every non-95% input | Functional API defect, not just a naming problem | Validate the range and compute `NormalDist().inv_cdf((1 + confidence) / 2)` |
| `win_rate_confidence_interval` uses 99% for every non-95% input | Same API inconsistency in experiments | Share a correctly specified confidence-quantile helper |
| `max_steps=10_000` and other execution/search limits | Different limits serve different purposes but can end processing silently or inconsistently | Name the purpose, validate input, and expose the stopping reason in results |
| Heuristic weights, normalization scales, tactical bonuses | Tunable choices rather than published game rules | Keep in evaluation/profile modules; persist resolved weights and avoid using them to alter legal moves |
| Checkers hardcoded 10/50 and UI mirror arithmetic 6/8/9 | Mostly rules and geometry, but duplicated across layers | Export stable game geometry in the view manifest where useful; avoid a repository-wide constants dump |

## Test and maintenance priorities

The passing suite demonstrates substantial coverage of ordinary paths. The missed failures show where the next tests should be concentrated:

1. **State contracts:** apply/undo, clone isolation, cached/uncached equivalence, exception unwinding, and chance sampling restoration across every phase. Include transition boundaries, not just common moves.
2. **Search semantics:** generated small trees with known exact values, stochastic branches, unequal chance probabilities, changing players, and labeled root bounds.
3. **Independent rule examples:** king capture blockers, first-completion ties, public-only claims, Odin leaders/openers, and Kingdomino place/select timing. Tests copied from implementation assumptions cannot establish conformance.
4. **Information boundaries:** entire UI messages and replay logs, plus agent observations and determinization, under changes to hidden state.
5. **Analysis validity:** duplicates must not create independent evidence; identical noisy model means must retain uncertainty; degenerate samples cannot establish certainty; holdout cannot select the claim it confirms; required strata and confirmation budgets must survive sharding/stopping; resume/merge must reject incompatible inputs.
6. **Release behavior:** a clean wheel installation, running outside the repository, plus optional RL dependency coverage in a dedicated job.

CI currently gates a narrow Ruff correctness selection, while full Ruff, formatting, and mypy are informational through `continue-on-error`. Coverage gating measures `engine`, `agents`, `algorithms`, and `games`; it does not measure the UI, strategy, RL, or experiment packages. Keep the useful debt reports, establish a baseline, and prevent new violations in changed code before making all historical style debt blocking.

Recommended implementation order: restore state/search correctness and hidden-information boundaries; reconcile rules with explicit variants; repair analysis and training evidence; then simplify architecture and consolidate configuration. Keep those changes in small, independently reviewable units so feature preservation can be verified throughout.

## Follow-up findings — 9 September

This pass extended the review into action-code round trips, complete board observations, Checkers evaluation and spatial analysis, rotating-batch tuning, and the dataset-preparation CLI. I reran the original targeted probes and the six-game contract traces. The 700 Python / 47 JavaScript test totals above remain the **6 September baseline**, not a newly executed full-suite result.

Fresh focused validation: `tests/test_checkers.py`, `tests/test_kingdomino_deep.py`, and `tests/test_strategy.py` — **87 passed**. The new probes expose cases absent from those tests.

Local follow-up evidence: `.codex_tmp/review_followup.py` and `.codex_tmp/review-followup-results.jsonl` (ignored scratch files). The findings and results are recorded below.

### R25 — P2: Kingdomino's observation tensor omits board and turn information

Location: [observation_tensor](../../../games/kingdomino/game.py).

The tensor scans a fixed square centered on the castle, from `-board_size//2` to its positive counterpart. The board's legal size constraint limits its total extent; it does not require that extent to be centered on the castle. For a size-5 kingdom, tiles may legally extend beyond coordinate 2.

**Reproduced through ordinary seeded play:** seed 3 reaches a board with 13 occupied cells, including `(-2,-4)` and `(-2,-3)`, while its tensor encodes only 11 occupied cells. Global score fields do not recover the missing terrain/crown geometry. A neural policy or exported learning observation therefore sees an incomplete position.

**Simple fix:** use a complete, explicitly versioned coordinate representation. A castle-relative square of side `2 * board_size - 1` covers every allowed extent without introducing dynamic camera transforms. Verify dimensions, action-coordinate alignment, and noncentral kingdoms; treat any tensor-shape change as a dataset/model schema change.

**Plan-audit extension, reproduced:** two constructed placement states with the same actor and board but active domino 8 versus 29 have identical tensors, although applying the same placement coordinates produces different terrain. Expanding the board window alone misses this defect. Encode the active domino, distinct decision phases, king/placement context, and visible current/next rows after R08's phase correction. Hidden future tiles must remain hidden. Update dimensions and schema checks together.

### R26 — P2: Checkers action encoding is not reversible

Location: [action_to_int / int_to_action](../../../games/checkers/game.py).

The integer uses only the origin and final square. Multiple complete capture routes share those endpoints. The decoder explicitly returns `None` whenever multiple legal actions match, even though `legal_actions_mask` marks that integer as legal.

**Reproduced:** a constructed king-capture position has two generated routes encoded as 1978; decoding 1978 returns `None`. Both routes in this particular fixture capture the same set of pieces in a different order. This establishes a codec contract failure, not proof that these two routes have different board outcomes. Recheck the fixture after fixing R06, because current capture generation itself is incorrect.

**Simple fix:** first canonicalize routes that produce exactly the same legal move result. If distinct outcomes still collide, use a Checkers-specific complete-move encoding with a documented schema rather than silently choosing one route. Do not replace the working global-column encoding used by 4IR. Acceptance requires every published legal ID to decode to its intended move.

The codec must also satisfy the existing [global action-space contract](../../../engine/game/base.py): fixed mask width per declared schema, IDs in range, and invalid IDs rejected. Updating a decoder without its mask, learning, and serialization consumers would leave the feature inconsistent.

### R27 — P2: Checkers spatial analysis uses an invalid board reflection

Location: [map normalization](../../../strategy/adapters/checkers.py), [map rendering](../../../interface/static/analysis.js).

The adapter folds columns using `min(col, 9-col)`, and the UI mirrors a value horizontally. On an even-width checkerboard, horizontal reflection changes square parity. This is not a symmetry of the playable-square layout. The player-1 row-only reflection has the same parity problem.

**Reproduced:** a legal opening ends at `(5,0)`, but the renderer's mirrored coordinate `(5,9)` is unplayable. Consequently the map visually attributes evidence to impossible destinations and the normalization is not a valid geometric equivalence.

**Simple fix:** keep actual coordinates initially and remove horizontal duplication. If actor-relative maps are needed, rotate both coordinates by 180 degrees for player 1 and test color/direction handling. Version regenerated map artifacts; do not relabel old counts as if collected with the new transformation. Also clarify that `mobility_after` currently measures the next player's available moves, normally the opponent's.

### R28 — P2: Rotating-batch tuning retains incomparable historical fitness

Location: [best-ever selection](../../../algorithms/evolutionary/genetic.py), [rotating seeds and validation](../../../cli/tune_heuristic.py).

Each generation can use a different evaluation batch, but `best_ever` retains its old score and competes with later candidates on that score without reevaluation. A lucky earlier batch can keep a configuration selected even after later comparisons favor another configuration. The CLI's optional validation evaluates the selected candidate; it does not compare it with the discarded generation winners.

**Reproduced with a controlled changing evaluator:** configuration A scores 1.0 then 0.0; B scores 0.8 then 0.9. The optimizer still returns A with stored fitness 1.0, although B wins the final generation. This demonstrates stale cross-batch selection; it does not establish which configuration has the best true expected performance in a real game.

**Simple fix:** for rotating batches, return the best individual from the final evaluated population, where all candidates share current-batch fitness. Existing elitism already carries generation winners forward for reevaluation. Retain fixed-batch best-ever behavior and independent validation for reporting. Save batch/generation identity with fitness and label historical scores accurately. This avoids a new shortlist/selection stage and does not claim to identify the true globally best configuration.

### R29 — P2: Checkers fast evaluation depends on cache warmth

Location: [heuristic_fast](../../../games/checkers/game.py).

The one-ply capture extension runs only when `_legal_cache` is already populated. It does not obtain legal moves itself. The value of the same state can therefore change after a read-only legal-move query. This couples evaluation semantics to earlier caller behavior.

**Reproduced:** a man at `(5,4)` with enemies at `(4,3)` and `(0,1)` evaluates to approximately `-0.142857` before calling `legal_actions` and `0.013158` afterward. The board and current player are unchanged. Search paths that already check terminal status may warm the cache, but direct callers cannot rely on that incidental ordering.

**Simple fix:** get actions through the public cached `legal_actions` method when quiescence is requested, or make the static and extended evaluators explicit. Cache warmth must not select the evaluation algorithm.

### Extension to R17: the CLI repeats the same split defect

The fallback in [cli.prepare_rl_dataset._hash_split_examples](../../../cli/prepare_rl_dataset.py) also splits duplicate positions across training and validation. The follow-up probe reproduces one identical example in each partition. Its provenance can then declare validation `held_out=True` merely because hash splitting was requested.

Fix both split entry points with one small shared grouping helper, and derive the held-out claim from verified partition separation. Preserve duplicate training examples if useful; group them together rather than relying on deduplication to hide the problem.

**Further source-traced gap:** [external validation loading](../../../rl/four_in_a_row_cnn.py) disables the internal split and independently loads `validation_dataset_path` without comparing its positions to training. A shared split helper alone would not cover this path. Validate canonical overlap before augmentation/training/output writes, including the same file, copied files, and reflections; genuinely disjoint external validation remains supported. This path was inspected, not executed with PyTorch.

[Promotion provenance](../../../rl/provenance.py) requires flags such as `hash_split` and `held_out`; its checksum verifies the validation file itself, not independence from the candidate's training corpus. Bind verified separation to both corpora and the canonicalization version, update scoring/promotion consumers, and account for prior training data on resume. Unknown historical lineage remains unverified instead of inheriting a held-out guarantee. This needs small checkpoint/sidecar additions, not a new provenance subsystem.

## Documentation audit outcome — 9 September

The updated plan covers every R01–R29 and the additional gaps above with changes, dependencies, and acceptance criteria. The final pass corrected Kingdomino's rules-before-observations dependency, requires semantic version metadata in the patch that changes semantics, and checks shard compatibility before aggregation. Default-configuration precedence and the existing global action-mask contract are explicit acceptance requirements. Architecture extraction remains conditional on demonstrated duplication and does not block independent correctness fixes.

Validation of this revision: all 29 finding IDs map to the 10 work packages, each package has acceptance criteria, and all 65 local document links resolve to existing files and valid referenced lines. Fresh synthetic checks reconfirmed the identical-block certainty/precision defect and the contradictory-holdout `+0.5` robust claim. These are reproduced failures to fix, not passing implementation regressions.

The simplicity pass removed the unnecessary tuning selection stage, corrected import-direction arrows, and made architecture extraction explicitly conditional. Action-ID uniqueness is required within a state, consistent with the existing API. The remaining Checkers codec choice and special endgame-rule checks must be resolved during their implementation packages.

This is a documentation completion milestone and a plan ready for implementation, not a guarantee that no further defect exists. Implementation, permanent regressions, and release validation remain outstanding; earlier full-suite totals above have not been rerun for these documentation edits.


## Implementation resolution — 10 September 2026

All R01–R29 have implementation changes, but the later plan audit found incomplete acceptance and remaining defects. The blanket closure statement was incorrect. Status annotations below and G01–G07 in REMEDIATION_PLAN.md supersede it. The original findings above describe the baseline, not the current implementation. Integration results, compatibility changes, and deliberately deferred architecture work are recorded in [REMEDIATION_PLAN.md](REMEDIATION_PLAN.md).

| Finding | Acceptance status after plan audit | Implemented correction | Existing evidence |
|---|---|---|---|
| R01 | Implemented; bounded regression evidence | Recursive apply/undo uses `finally`; asynchronous agents search clones; interrupted results expose completion metadata. | `tests/test_remediation_search.py`, `tests/test_remediation_ui.py` |
| R02 | Verification open — G07 | Chance children use full windows so bounds are never averaged as exact expectations. | Chance-tree differential fixture in `tests/test_remediation_search.py` |
| R03 | Verification open — G07 | Root bounds/coverage are explicit; exact teachers and belief aggregation reject incomplete or bounded targets. Timeout values are finite or null. | `tests/test_remediation_search.py`, `tests/test_search_data.py` |
| R04 | Implemented; bounded regression evidence | Odin KEEP undo restores the actor. | `tests/test_remediation_rules.py` |
| R05 | Implemented; bounded regression evidence | Per-connection viewing rights gate private actions, schemas and hands; live and historical chance labels are redacted. | `tests/test_remediation_ui.py`, `tests/test_interface_live_updates.py` |
| R06 | Implemented; bounded regression evidence | Captured Checkers pieces remain blocking until the full capture route completes. | Captured-piece reversal fixture in `tests/test_remediation_rules.py` |
| R07 | Implemented; bounded regression evidence | Odin leader-only uniform-hand finish, singleton/full-uniform opening, and independent rotating hand starter. | `tests/test_odin.py`, `tests/test_remediation_rules.py` |
| R08 | Implemented; bounded regression evidence | Kingdomino exposes the next row before placement; each king places then selects before the next king acts. | Full seeded 2/3/4-player phase/undo traces in `tests/test_remediation_rules.py`, Kingdomino suites |
| R09 | Implemented; bounded regression evidence | Schotten completion order is recorded, copied and undone for equal formation ties. | `tests/test_remediation_rules.py`, Schotten suites |
| R10 | Implemented; bounded regression evidence | Public claim proof excludes played cards only; private hand knowledge cannot justify a public claim. | `tests/test_remediation_rules.py`, no-cheating suites |
| R11 | Reopened — G05 | Main maps use seed-cluster uncertainty, equal instrument weighting and unavailable degenerate inference; main-map unclean/incomplete exclusions are counted. Claim counts, finite-input handling and secondary consumers remain open under G05. | `tests/test_remediation_statistics.py`, `tests/test_strategy.py`, Atlas JavaScript tests |
| R12 | Reopened — G03 | Discovery defines directions and treatment families. Robust status needs independent held-out confirmation, required model/profile coverage and minimum independent blocks in both partitions. | Positive and negative confirmation fixtures in `tests/test_remediation_statistics.py` |
| R13 | Implemented; bounded regression evidence | Reconstructed 4IR grids initialize matching bitboards. | Immediate-win reconstruction in `tests/test_remediation_data.py` |
| R14 | Implemented; bounded regression evidence | Checkers man moves reset non-progress; material-specific draw deadlines are preserved and cannot restart through captures. | Checkers suites and `tests/test_remediation_rules.py` |
| R15 | Implemented; bounded regression evidence | Checkers reuse keys include the full repetition history and relevant clocks. | Equal-board/different-history fixture in `tests/test_remediation_rules.py` |
| R16 | Implemented; bounded regression evidence | Kingdomino and Odin chance undo restores the exact removed deck index and transition state. | Game contract suites and seeded Kingdomino traces |
| R17 | Reopened — G01; verification G07 | Shared canonical split groups duplicates and 4IR reflections. External validation is checked before augmentation/training; promotion verifies corpus hashes and actual checkpoint training keys. | `tests/test_remediation_data.py`, `tests/test_rl_course.py`, `tests/test_four_in_a_row_rl.py` |
| R18 | Reopened — G04 | Holdout membership is a seed hash; per-run intervention quotas allocate to both partitions when eligible capacity permits; serial discovery stopping retains holdout collection. Parent-wide scheduling remains open under G04. | `tests/test_strategy.py`, `tests/test_remediation_statistics.py` |
| R19 | Reopened — G02/G03/G05 | Source, weights, semantics, budgets, planned arms and per-run schedules are persisted; resume/merge compatibility checks are implemented. Reader guards, finalized confirmation and exact inference-policy metadata remain open. | Strategy resume/merge tests and changed-source regression |
| R20 | Reopened — G04 | Shards preserve every requested lineup/profile, validate exact budgets and reject unsupported allocations before launch. Merged schedules retain source partitions. | Shard coverage/budget and seed-membership regressions |
| R21 | Implemented; bounded regression evidence | Takeback restores the previous human decision including subsequent AI/chance actions. | `tests/test_remediation_ui.py` |
| R22 | Implemented; bounded regression evidence | Session-owned advancement survives reconnect; cancellation retains worker ownership, revision checks reject stale work, and removal/expiry/shutdown invalidate sessions. | Deterministic blocked-worker, exception, reconnect, removal and shutdown tests in `tests/test_remediation_ui.py` |
| R23 | Verification open — G07 | Wheels contain UI assets and default weights; package-relative fallback preserves local/explicit configuration behavior. | `tests/wheel_smoke.py`, installed-wheel CI job |
| R24 | Implemented; bounded regression evidence | Generic CLI truthfully reports collection/demo mode; snapshots are stable, chance sampling respects weights, limits are explicit, resume paths use `Path`. | Self-play/CLI suites, actual learning/resume tests |
| R25 | Implemented; bounded regression evidence | Kingdomino observations include the current tile/queue, indices, distinct phases, pending draws and every reachable board cell. | Tile 8 versus 29 and off-center cell fixture in `tests/test_remediation_rules.py` |
| R26 | Implemented; bounded regression evidence | Checkers canonical routes have unique legal IDs, including same-endpoint captures; decoding resolves the current legal route. | Same-endpoint fixture, codec contract suite; additional 10,000-board stress probe |
| R27 | Implemented; bounded regression evidence | Checkers maps use actual playable coordinates; post-move mobility identifies its player. | Checkers strategy tests and Atlas JavaScript regression |
| R28 | Implemented; bounded regression evidence | Rotating GA batches return the best candidate from the final evaluated population; fixed-batch best-ever selection remains. | Deterministic A/B fixture with one and two workers in `tests/test_remediation_statistics.py` |
| R29 | Implemented; bounded regression evidence | Checkers tactical evaluation populates required legal actions consistently regardless of cache warmth. | Cold/warm cache fixture in `tests/test_remediation_rules.py` |

The implementation addresses portions of the additional plan gaps: full versus selected root coverage, worker exceptions and queued cancellation, representation versions, split lineage, independent confirmation, incomplete intervention pairs, filtered analysis and exports, package resources, and RL-enabled CI. No new framework or service layer was introduced. Coverage is incomplete where the current status above refers to G01–G07.


## Reopened acceptance after plan audit — 10 September 2026

The action list at this checkpoint was G01–G07 in [REMEDIATION_PLAN.md](REMEDIATION_PLAN.md#current-acceptance-status-and-next-work). This audit did not discard the implemented rule/search/session fixes or the prior passing tests. It corrected the claim that all producer/consumer contracts and promised acceptance cases were complete. The subsequent resolution below records the fixes.

| Follow-up | Evidence established in this audit | Classification |
|---|---|---|
| G01 — Training versions | Correctly sized Schotten data declaring rules/observation/codec version 999 passes trainer validation; checkpoint dimensions do not establish semantics. | Reproduced; R17/package 5 reopened |
| G02 — Historical consumers | Filtered/missing-JSON reads use current analysis, replay uses current rules, without supported-version checks; comparison equality is not reader compatibility. | Source-traced; R19/packages 7–8 reopened |
| G03 — Confirmation finalization | The positive fixture still yields robust with status `running` and rules/analysis version 0; frozen claims are constructed on each read. | Reproduced and source-traced; R12/R19 reopened |
| G04 — Parent intervention schedule | Seed 42, 4IR random, 120 matches: one versus two shards changes intervention seeds despite identical observational seed counts. Parallel exact-count checks also conflict with adaptive discovery specifications. | Schedule reproduced; adaptive path source-traced; R18/R20 reopened |
| G05 — Remaining statistical consumers | Initiative reports 160 samples for 40 independent discovery seeds; a sign-flip input containing NaN yields p=0.0004997501249375312. Opening/precision paths and effective draw metadata remain inconsistent. | Count/non-finite cases reproduced; remaining consumers source-traced; R11 reopened |
| G06 — Atlas scope | Player filtering is local while JSON exports every player count; original summary persists after chart filtering. Existing mocked chart test does not verify API/export scope. | Source-traced; package 8 reopened |
| G07 — Acceptance coverage | Missing named boundary tests and limited wheel/configuration smoke scope do not justify complete acceptance. | Verification gap; no additional production failure claimed |

Fresh focused verification: **29 passed** in the existing conda environment, Python 3.12.13. Synthetic failures above are additional probes and remain unfixed in this documentation-only pass. Prior full-suite results remain a historical checkpoint. Closing these follow-ups requires the bounded fixes and permanent acceptance tests listed in the plan; no architecture rewrite is proposed.

## Final follow-up resolution — 11 September 2026

The seven follow-ups are implemented and covered by permanent regressions. This resolution supersedes the reopened statuses in the 10 September table. The detailed implementation/evidence mapping and final validation record are in [REMEDIATION_PLAN.md](REMEDIATION_PLAN.md#final-implementation-record--11-september-2026).

- **G01 / R17:** shared semantic validation now guards training, inference and resume. Unsupported resume fails before model/output creation. Known legacy 4IR remains unverified; current Schotten rules and encoding are required. Same-path and partial-overlap external validation cases reject before outputs.
- **G02 / R19:** unsupported historical artifacts remain descriptively inspectable without current inference, replay or new robust claims. Cached and missing-JSON paths, equal-but-unsupported versions and unchanged artifact bytes have regressions.
- **G03 / R12/R19:** finalization validates the stored campaign schedule and persists confirmation once. Completed reads reuse stored claims; filtered/running/failed/partial views cannot create robust qualifications. A controlled positive fixture exercises the public runner/catalog path, alongside rejection fixtures.
- **G04 / R18/R20:** shards consume one parent intervention/holdout/seed/arm schedule. Parallel adaptive precision requests reject before execution. Seed-dependent games and multiplayer schedules have invariant-plan regressions.
- **G05 / R11/R19:** independent sample counts, finite-input guards, seed-grouped secondary consumers, planned-arm eligibility and actual inference settings now agree. Missing planned treatments remain in multiplicity correction.
- **G06 / analysis UI:** player/model/profile/phase filtering, summaries and exports carry explicit scope. Stale requests cannot overwrite newer evidence, and failures clear obsolete evidence and disable exports.
- **G07 / R02/R03/R17/R23:** added targeted chance/timeout/terminal/consumer/data regressions, permanent seeded Checkers codec stress and installed-wheel asset/configuration checks.

README, architecture, interface, strategy, RL, minimax, game-theory and changelog documentation now describe these implemented contracts and compatibility limits. The existing framework/game/rules/UI/analysis layers remain; optional extraction work is deferred. The validation record distinguishes passing functional checks from existing static debt and from unperformed exhaustive rules exploration, browser playthroughs, remote CI/deployment and strength tournaments. No zero-defect guarantee is implied.
