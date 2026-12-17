# Optimization contracts

The baseline is [11ff0c4](https://github.com/nico-carvalho/GameEngine/commit/11ff0c4b5ff5c929d20cf33ed34aea0ef70b9e60).

## Repeatable checks

The [probe](../tools/optimization_probe.py) records the current settings separately
from its low-budget timing workload. From the repository root, run

```bash
python -m pytest -q tests/contracts/test_optimization_baseline.py tests/contracts/test_state_isolation.py tests/contracts/test_no_cheating.py tests/algorithms/test_search_boundaries.py tests/algorithms/test_search_unwinding.py
python -m tools.optimization_probe --profiles
python -m tools.optimization_probe --timings 5 --games kingdomino odin
```

Omit `--games` for all registered games. The CLI reports JSON to stdout.
Use a clean checkout without locally promoted weights to compare the default
profiles. The regression test changes to a temporary directory to isolate
those overrides. The [fixture](../tests/fixtures/optimizations-11ff0c4.json)
is a reviewed snapshot from an archive of the reference commit with the probe
added. It uses the first 96 bits of SHA-256 over sorted, compact JSON.

- Each game has one trace of up to 24 positions, game seed and walk seed 19,
  default options and default player count. The probe records the actor, ordered
  action codes, per-seat observation tensor digests, chance or terminal flags
  and selected move. It exercises a sibling branch before the selected move,
  checks undo, then advances. An exact key can be absent, so the probe also
  compares legal moves and observations. It never writes private hands to disk.
- Each game has separate fingerprints for its code-default heuristic weights and
  each of eight automated agents. The original 392 configurations use seven
  constructions per model and master seed 19. The [historical check](../tests/contracts/test_optimization_baseline.py)
  replays the original interactive and tournament settings and omits the
  subsequently added board identity field when computing the reference digest.
  The original traces and expected hashes remain unchanged.
- The current probe lists 448 configurations. For each of 56 game/model pairs,
  compare `web`, `interactive` and `tournament` against the original browser.
  Compare `legacy_batch` against the old tournament, and `ga_opponent`, `tiny`,
  `default` and `strong` against their own earlier results. Check `board_rules`
  directly for variable boards. The [playing tests](../tests/contracts/test_play_profiles.py)
  check the live factories and the [arena tests](../tests/experiments/test_arena.py)
  exercise deal selection and seat rotation.
- If a digest changes, compare `--profiles` on both revisions or compare the
  first differing step returned by `walk(make_game(key, seed=19))`. Establish
  the cause before updating any expected value. Check the actual per-move
  policy and cache invariants separately. A configuration match alone cannot
  prove search equivalence.

## Game-owned state

Use the timing command above with `--games KEY` for each row. Run the linked
test files with `python -m pytest -q`. In addition to opening traces, preserve
the endgame, chance and repetition witnesses below.

| Game and owner | Key, lifetime and invalidation | Focused evidence |
|---|---|---|
| [Four-in-a-Row](../games/four_in_a_row/game.py), [evaluation](../games/four_in_a_row/evaluation.py) | Pure window and centre tables depend on board shape. Mutable masks follow each drop and undo. Only symmetry-invariant evaluation can share canonical values. Translate cached columns back. Tree and particle reuse retain physical orientation. | [Mirrors and directional evaluator](../tests/algorithms/test_search_boundaries.py), [shape changes](../tests/contracts/test_state_isolation.py) |
| [Checkers](../games/checkers/game.py) | Legal list belongs to a position version. Restore both on undo. Repetition data and draw clocks belong to the search key. Encoded paths are local to the position. | [Long diagonal witness](../tests/games/checkers/test_checkers_draw_clock.py), [maximum capture and clocks](../tests/games/checkers/test_capture_and_history.py), `python -m tests.checkers_codec_stress` |
| [Schotten Totten](../games/schotten_totten/state.py) | Pure formation and completion results depend on card signatures and masks. Invalidate the public pool on play, claim, draw, undo and resampling. Preserve completion order and pending phases. | [Recorded progression](../tests/games/schotten_totten/test_schotten_progression.py), [hidden pools](../tests/contracts/test_state_isolation.py) |
| [Kingdomino](../games/kingdomino/board.py) | Orientations and placement skeletons are reusable geometry. Domains, origins, adjacency, symmetry and placement scores belong to one board. Restore after placement or undo and isolate clones. The exact simulated world includes tile IDs and stack order. Actor information excludes hidden order. | [Board and draft](../tests/games/kingdomino/test_draft_and_placement.py), [clone isolation](../tests/contracts/test_state_isolation.py) |
| [Odin cards](../games/odin/cards.py), [policy](../games/odin/policy.py) | Pure play enumeration and hand structure use immutable signatures. Re-evaluate the live table and KEEP phase. Public trick discards change the belief key. Greedy evaluation and search leaves have distinct semantics. | [Public knowledge](../tests/games/odin/test_odin_public_knowledge.py), [rollout](../tests/games/odin/test_odin_rollout_policy.py) |
| [Both Klondike variants](../games/solitaire/state.py) | Keep exact, public, canonical and progress caches distinct. Invalidate on mutation, reveal, recycling, resampling or repeat-count change. Undo restores history and keys. Include the variant and known stock order where applicable. | [129-move win and empty columns](../tests/contracts/test_solitaire_variants.py), [ordering after undo](../tests/contracts/test_state_isolation.py), [repeat history](../tests/games/solitaire/test_stock_repetition.py) |

## Model-owned state

- [Random](../agents/factory.py) and [heuristic](../agents/weights.py) use distinct per-seat streams
  and weight selection. Check [tournament factories](../tests/experiments/test_tournament_factories.py) and [seed streams](../tests/experiments/test_tournament_streams.py).
  The [Solitaire heuristic](../agents/solitaire_heuristic_agent.py) additionally
  owns a bounded table keyed by canonical public position and remaining depth.
  Respect generation and reset, path cycles, depth 2, width 6, 96 nodes,
  25 ms and 4,096 entries. See [Solitaire tests](../tests/games/solitaire).
- The [tableau sequence cache](../games/solitaire/placement.py) retains up
  to 8,192 immutable signatures of rank, colour and visibility. A changed
  column has a different key. [Priority scoring](../games/solitaire/strategy.py)
  shares progress signatures only within one candidate list. Keep the
  [move and mask checks](../tests/games/solitaire/test_move_contract.py)
  parametrized over both rules.
- [AlphaBeta](../algorithms/minimax/search.py) owns [transpositions](../algorithms/minimax/transposition.py) for one
  search, including depth, root player and node kind. Preserve exact and bound
  semantics, full-window chance children, single-player and Maxⁿ branches,
  timeout unwinding and the last completed depth. [Belief AlphaBeta](../agents/belief_alphabeta_agent.py)
  samples internally. Keep its world count and risk setting distinct from
  [external sampling](../agents/determinization.py). Check [search semantics](../tests/algorithms/test_search_semantics.py)
  and [determinization statistics](../tests/agents/test_determinization_reporting.py).
- [MCTS and its fast variant](../agents/mcts_agent.py) own the per-agent tree.
  Reset between matches. Use the physical reuse key, and keep reuse off by
  default across imperfect-information worlds. A request of −1 selects game
  truncation. Preserve live phase extensions and the separate safety cap.
- [IS-PUCT and its fast variant](../agents/is_puct_agent.py) key nodes by actor
  and information state. Refresh particles on a key change, isolate working
  samples and clear banks on reset. Check [reuse](../tests/agents/test_agent_selection.py)
  and [bounded profiles](../tests/experiments/test_profile_search_agents.py). Both fast
  model families use truncation 8 and adaptive stopping. The default 25 ms
  budget is cooperative. Their iteration-limit semantics differ.
- The shared [playing profile](../ARCHITECTURE.md#playing-profiles) uses 20
  outer worlds when applicable, four for either Solitaire variant. Standard
  Klondike MCTS disables the game rollout policy. It and AlphaBeta use rules
  mode. AlphaBeta gets 25 ms per inner search. Keep distinct experimental
  budgets explicit when comparing to previous runs.

## Interpreting measurements

Each timing row measures a fresh agent and a repeated decision on the same
opening. Process-level pure caches may already be warm. The second call can
reuse state and advance RNG streams. Both moves must be legal. Timings use
the tiny benchmark profile, depth 1 for tree search, one outer world where
applicable and the same game and agent seed. Output includes work counters
where the agent exposes them. For a comparison, interleave both versions on
the same machine, group by game and model, and compare equal workloads.
Use [paired matches](BENCHMARKS.md) to evaluate playing strength separately.

### Reference measurements on 11ff0c4

Windows 11, Python 3.12.13, NumPy 2.5.1. Five opening seeds 19–23,
eight agents per game, 280 fresh agents and 560 timed decisions.
The table summarizes 40 observations per column per game in milliseconds,
using the nearest rank for p95. These mixed-model numbers describe this run.
They are unsuitable as per-agent thresholds on shared CI machines.

| Key | First median | First p95 | Repeat median | Repeat p95 |
|---|---:|---:|---:|---:|
| checkers | 17.758 | 140.697 | 17.088 | 127.512 |
| four_in_a_row | 5.848 | 28.870 | 5.354 | 30.370 |
| kingdomino | 2.738 | 26.212 | 2.710 | 25.909 |
| odin | 4.009 | 26.011 | 2.820 | 25.652 |
| schotten_totten | 11.765 | 76.264 | 12.265 | 50.560 |
| solitaire | 4.797 | 31.675 | 5.205 | 29.742 |
| solitaire_legacy | 3.388 | 27.433 | 4.363 | 26.851 |

### Interleaved check for phases 0 and 1

Two further runs per revision used the same five seeds in the order reference,
candidate, candidate, reference. Across 1,120 paired decisions, all settings
matched. Seven agents chose the same moves in all 980 comparisons.
`mcts_trunc_8_fast` differed on 29 of 140 decisions. Even two runs of
11ff0c4 differed on 20 of 70 decisions for this agent. Its 25 ms limit
allows the iteration count to vary. Check legality, work and latency
separately for time-limited searches. These samples do not measure strength.

### Follow-up checks

On the standard options with seed 19, the three playing profiles matched
the previous browser settings across all 56 pairs. The historical batch,
tuner and three matrix budgets matched their earlier settings across
the remaining 280 records, excluding the new board identity field. These
are configuration comparisons. Use the same time budget and machine for
latency comparisons.

The original CLI differences for fast keys and legacy Solitaire depth are
covered by [serial and spawned tournament checks](../tests/experiments/test_tournament_factories.py).
Atlas campaigns record source paths and content. Finish outstanding runs on
their original revision.

For the Klondike extraction, seeds 2, 19, 61 and 73 produced 1,652 positions
across the two variants. Ordered moves, priority candidates, priors, actor
observations and 172 depth-two searches matched the preceding implementation.
All 64 first and repeat decisions in the two-seed timing probe agreed.

For the Minimax extraction, 90 before/after searches matched on ordered
root scores, bounds, choices and node counts. The comparison used seeds
19 and 61, all seven games, two and three players for Odin and Kingdomino,
Minimax and the four cache/exact-score combinations of AlphaBeta.
See [cache and restoration checks](../tests/algorithms/test_minimax_modules.py).

The following throughput check used Python 3.12.13 on Windows. The pre-extraction
and extracted AlphaBeta implementations ran in one process with seed 19,
exact root scores and a fresh transposition table per call. After two warm-up
pairs, 50 pairs per game alternated execution order. Each pair searched the
same opening and returned identical root results and node counts.

| Game | Depth | Nodes | Median nodes/s before | Median nodes/s after | Median paired change |
|---|---:|---:|---:|---:|---:|
| Four in a Row | 5 | 1,132 | 14,806 | 14,907 | −0.24% |
| Checkers | 4 | 744 | 8,848 | 8,812 | −0.71% |
| Solitaire | 4 | 287 | 13,345 | 13,400 | +0.70% |
| Solitaire legacy | 4 | 753 | 13,444 | 13,377 | −0.47% |

The final column takes the median of the relative changes within pairs.
Separate process measurements varied more with load. These figures describe
four openings on this machine and do not establish a general speedup.
