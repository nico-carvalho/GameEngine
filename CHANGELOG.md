# Changelog

## Unreleased

### Playing and training

- Play any browser opponent through `gt-arena` or a sequential tournament.
  Computer-only tournaments also support multiple workers. Arena matches
  leave Elo unchanged.
- Tournament and default scorecard budgets now follow the browser. Compare
  old scores using the recorded settings. Use `--profile tiny` for a small
  scorecard and `--profiles tournament` for a matrix at playing strength.
- Validate teacher actions and board identity before training. Dataset
  generation stages rows and their manifest before replacing existing data.

### Package and command migration

- The Python distribution is now `game-theory-ai-agent`. In an existing
  environment, uninstall `odin-game-ai` before reinstalling the project with
  your usual extras. Python module paths are unchanged.
- Replace the `odin-` prefix with `gt-` in shell scripts, for example
  `gt-play` and `gt-tournament`. The framework logger now uses `gt`.
  The game key `odin` still selects the card game.

### Corrective verification

- Preserve registered game identity across callable factories and derived games.
  Separate RL deduplication by rules and codec while retaining v4 split keys.
- Respect explicit search and per-seat sampling budgets. Report each distinct
  budget when a custom factory varies it across deals. Exclude capped games
  from Elo and promotion. Scorecards count cutoffs as descriptive losses.
  Handle human cancellation before Elo updates.
- Propagate strict match errors from tournament workers with the partial result.
  Keep the sampling profile of agents returned by custom factories.
- Align MCTS tree reuse between profiler and benchmark. Pass `--reuse-tree`
  to reproduce earlier profiler runs on the experimental budgets.
- Apply Atlas profile deduplication to match details and pooled regret.
- Record effective search deadlines in Atlas and count equivalent profiles once
  in pooled evidence. Remove the unused Python `rl_checkpoint_dir` keyword
  from scoring and benchmark helpers. The old CLI option emits a warning.
- Isolate sampled private hands, score caches and physical search roots.
- Record failed decisions and caps separately, derive paired streams and
  verify scored weight identities before heuristic publication.
- Require revision-aware browser actions and Undo. Expire orphaned
  sessions and allow selection between complete Checkers capture routes.
- Update Atlas analysis to v5 and map coordinates to v3. Verify complete
  publications, recover interrupted exports and freeze confirmation plans.
- Use RL metric v3 for deployed tactical selection. Enforce independent
  training, validation and final evidence and the full qualification roster.

- Align tournament streams and evaluator overrides across worker counts.
  Exclude setup failures and require traceable, bounded paired evidence
  for heuristic promotion.
- Freeze comparator arms, verify planned shards and committed SQLite pages,
  and recover interrupted Atlas publication before the first marker.
- Require actor-relative training inputs and checkpoint evidence for RL
  qualification.

### Games and rules

- Add International Checkers with compulsory maximum captures, promotion,
  repetition tracking and endgame draw clocks.
- Use King-only empty columns for classic Klondike. Select
  `solitaire_legacy` for the previous any-rank rule. Saved games and
  experiments carry the variant and rules version.
- Correct Schotten Totten claim, draw and turn progression, including the
  last playable card and actions after a win.
- Correct Kingdomino setup, tile placement and hidden-stack sampling.
  Draft evaluation now accounts for legal placements of the visible tile.
- Correct Odin opening turns and public pickup information. Search and
  rollouts now account for penalty points and multi-card responses.

### Play and analysis

- Add Strategy Atlas campaigns, paired opening experiments, decision replay,
  scoped exports and independent confirmation of strategy claims.
- Protect live game control with an owner token. Spectators receive public
  views, and terminal prompts respect the acting human's observation.
- Discard stale AI moves and messages after Undo or session changes.
  Reconnecting to a finished game no longer repeats game-over notifications.
- Preserve the AI opening before the first human move. Allow a session to
  reach a human decision or terminal state exactly at its step limit.
- Report solo losses, abort reasons and winners even when labels are missing.
  The match viewer excludes aborted matches from its win percentages.
  Arena and tournament win rates count every attempt.

### Search, evaluation and learning

- Correct chance weighting, symmetry reuse and root score bounds.
  Distinguish completed search work from timeouts and fallback moves.
- Seed stochastic tuning opponents and separate browser agent and sampling
  streams. Aggregate votes and work across sampled hidden worlds.
- Correct multiplayer ties, forfeit rewards and seat rotation. Restrict
  Solitaire progress credit to clean losses and compare promotion candidates
  against a measured incumbent.
- Validate teacher targets and checkpoint versions. Group duplicate and
  reflected inputs before splitting, check final holdout independence and
  correct top-three accuracy.
- Keep neural and guarded diagnostic agents in the dedicated learning
  workflow. The legacy `minimax` factory now builds Minimax.

### Packaging and development

- Bundle default configurations, browser assets and the final tactical corpus.
  Retain the npm lockfile and test installed wheels outside the checkout.
- Extend CI to `dev`, add CPU learning and renderer checks, and run static
  checks across the runtime packages.
- Remove the project MIT declaration. Dependency licenses are unchanged.

See [validation](docs/VALIDATION.md) for reproduction commands and dated results.

## 0.1.0

- Initial generic game AI framework with core game interface, CLI play,
  baseline agents, and first game implementations.
