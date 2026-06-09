# Card-Game AI Improvement Roadmap

## Summary
Build strength around the real hard problem for Schotten Totten/Odin: imperfect information. Do not add random new algorithms or GPT decision layers. Keep the families as requested: heuristics + alpha-beta, MCTS, and RL. The main architecture should become:

`belief/range model -> scored alpha-beta and IS-PUCT MCTS -> search-generated RL policy/value training -> RL-guided search`

Do this in stages, starting with Schotten Totten first because it is 2-player, smaller, and already has the richest tuned heuristic. Apply the same abstractions to Odin after the APIs are stable.

## Current Status (April 30, 2026)
- Generic search contracts are now first-class on `Game`: `state_key`,
  `information_state_key`, `belief_model`, `policy_priors`,
  `recommended_alphabeta_depth`, `recommended_mcts_truncation`,
  `chance_outcomes_bucketed`, and `sample_chance_action`.
- Alpha-beta has root `SearchResult` scoring, optional iterative deepening,
  transposition table stats, chance bucketing, Star1 pruning, and cross-game
  legality/stat tests.
- `BeliefAlphaBetaAgent` is implemented and game-agnostic. It samples K worlds
  only for imperfect-information games; perfect-information games collapse to
  one effective world so 4 in a Row does not repeat the same search K times.
- `InformationSetPUCTAgent` is implemented as the experimental imperfect-info
  MCTS path. It uses `belief_model`, public `information_state_key`,
  `policy_priors`, optional time budgets, and the shared rollout/value hooks.
- MCTS tree expansion uses `chance_outcomes_bucketed`; rollout and environment
  chance resolution use `sample_chance_action` for exact direct sampling.
  Schotten Totten overrides that hook with an O(1) uniform deck draw.
- `cli.fair_benchmark_search` compares `mcts` vs `is_puct` and `alphabeta`
  vs `belief_alphabeta` through `experiments.match_runner.run_match`, so the
  same no-hidden-info wrapper is used as tournaments and the web UI.
- Search-data generation is generic. The Schotten Totten search-policy MLP is
  still the first concrete fixed-action model; the generic neural search-policy
  loader remains future work.

## Key Changes
- Add a shared `BeliefModel` interface with a default uniform implementation over existing `sample_determinization`.
- Implement game-specific belief models for Schotten Totten, then Odin:
  - sample hidden opponent hands/decks consistent with public information;
  - assign lightweight range weights from visible board pressure, played cards, hand sizes, and phase;
  - keep all policy inputs legal-information-only.
- Add a root scoring API for search:
  - alpha-beta can return `{action: value}` instead of only one action;
  - MCTS can return visit counts, Q values, and optional priors;
  - use this for belief aggregation, diagnostics, and RL data generation.
- Add `belief_alphabeta` as a new experimental agent key, leaving current `alphabeta` behavior unchanged:
  - sample K belief worlds;
  - run alpha-beta root scoring per world;
  - aggregate by `mean - risk_lambda * std`;
  - use existing `heuristic_fast`, chance bucketing, move ordering, and Star1.
- Add `is_puct` / Information-Set PUCT MCTS as the main MCTS upgrade:
  - sample hidden worlds from `BeliefModel`;
  - use information-state nodes instead of exact hidden-state nodes;
  - use heuristic priors for PUCT selection;
  - use heuristic/value leaf evaluation at truncation depth;
  - keep current UCT MCTS available as `mcts`.
- Improve heuristics by tuning and exposing components, not by inventing more terms first:
  - add `evaluate_components()` for Schotten Totten and Odin;
  - keep weighted `evaluate()` as the only public score;
  - retune weights against stronger opponents: `belief_alphabeta`, `is_puct`, and current best RL.
- Extend RL in three steps:
  - search imitation: train policy/value models from alpha-beta scores and MCTS visit distributions;
  - self-play league: train against old checkpoints plus heuristic, alpha-beta, and MCTS agents;
  - RL-guided search: use policy as PUCT priors and value as leaf evaluator.
- Defer CFR/Deep CFR as a separate research track. It is relevant for poker-like games, but it would be a fourth algorithm family and is not the best next step for this codebase.

## Implementation Order
1. **Preflight and baselines**
   - Keep the existing review fixes locked: no dead UI options, 4-in-a-row cell clicks work, heuristics use public state helpers.
   - Establish benchmark scripts for Schotten Totten and Odin: random, heuristic, alpha-beta, MCTS, current RL where available.
   - Record win rate, Elo, average move latency, p95 latency, and illegal-action failures.

2. **Search result API**
   - Add a compact `SearchResult` / `ActionScore` structure with chosen action, per-action values, visits, priors, elapsed time, and node/simulation count.
   - Update alpha-beta and MCTS internals to optionally return this structure.
   - Keep `Agent.select_action()` unchanged; agents store the richer object in `last_search_stats().extra`.

3. **Belief model**
   - Add `Game.belief_model(state, player_id)` with a safe default backed by uniform `sample_determinization`.
   - Implement `SchottenTottenBeliefModel` first.
   - Implement `OdinBeliefModel` second, handling N-player hand sizes and deal deck.
   - Do not expose hidden cards to observation tensors or policy networks.

4. **Belief alpha-beta**
   - Add `BeliefAlphaBetaAgent`.
   - Use alpha-beta root scores across K sampled worlds.
   - Aggregate by risk-adjusted score: `mean - risk_lambda * std`, default `risk_lambda=0.25`.
   - Add CLI key `belief_alphabeta`; do not replace existing `alphabeta` until benchmarked.

5. **Information-Set PUCT MCTS**
   - Add heuristic policy prior hook: default uniform, game-specific priors for Schotten Totten/Odin.
   - Add PUCT selection: `Q + c_puct * prior * sqrt(parent_N) / (1 + child_N)`.
   - Add information-state keys based on public observation, not exact hidden state.
   - Add CLI key `is_puct`; keep existing `mcts` as the stable baseline.

6. **RL from search**
   - Add a generic search-data generator:
     - input: game, agent/search teacher, number of games;
     - output: observation tensor, legal mask, policy target, value target, metadata.
   - Start with Schotten Totten MLP policy/value because its observation tensor and action space are fixed.
   - Add Odin after deciding supported player counts; default to 2-player Odin first.
   - Train policy from MCTS visit counts or alpha-beta score softmax, and value from final outcome.
   - Use checkpoints only if they beat previous best in Elo/tournament evaluation.

7. **RL-guided search**
   - Allow PUCT to accept a neural policy prior and neural value function.
   - Keep heuristic fallback if no checkpoint exists.
   - Add evaluation matches: neural-only, heuristic PUCT, neural-prior PUCT, neural-prior+value PUCT.

## Test Plan
- Unit tests:
  - belief samples preserve public state, hand sizes, legal actions, and no-cheating invariants;
  - belief sampling is deterministic with seed;
  - alpha-beta root scores include every legal root action;
  - risk aggregation chooses stable legal actions;
  - PUCT priors normalize over legal actions only;
  - information-state keys do not include hidden hands/deck order.
- Integration tests:
  - `belief_alphabeta` and `is_puct` produce legal moves in Schotten Totten and Odin;
  - tournaments run without hidden-info leakage;
  - RL dataset generation stores only legal observations and legal policy targets.
- Regression tests:
  - existing `alphabeta`, `mcts`, and `heuristic` behavior remains available;
  - 4-in-a-row RL still trains and loads;
  - UI agent manifests remain valid.
- Benchmarks:
  - compare win rate and latency vs current `heuristic`, `alphabeta`, and `mcts`;
  - require statistically meaningful improvement before promoting defaults.

## Assumptions
- Schotten Totten is the first target; Odin follows once the belief/search APIs are stable.
- Existing `alphabeta` and `mcts` agent keys remain backward-compatible.
- New stronger agents are exposed under experimental keys first.
- RL should learn from observations and search targets, not from hidden full state.
- GPT/LLM remains outside the playing-strength roadmap.
