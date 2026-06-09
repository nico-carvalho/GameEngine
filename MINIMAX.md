# Minimax / AlphaBeta Search

Reference for `algorithms/minimax/search.py` and
`agents/tree_search_agent.py`.

## Algorithms

| Function | Use |
|---|---|
| `minimax_search` | Basic deterministic 2-player search. |
| `alphabeta_search` | AlphaBeta pruning for 2-player games and MaxN fallback for N-player games. |
| `alphabeta_iterative_deepening` | Time-budgeted AlphaBeta with transposition-table support. |

Search returns either an action or a `SearchResult` containing root values,
action scores, timing, and node counts.

## Depth Semantics

Depth counts transitions, including chance transitions.

This matters for stochastic games. If chance nodes did not consume depth,
Kingdomino and Schotten Totten could expand huge chance branches before the
search budget decreased.

Rule:

- Root applies one candidate action.
- Every later player or chance transition consumes depth.
- Depth zero evaluates the state, even if it is currently a chance phase.

## Chance Handling

At chance nodes, search computes expected value over chance outcomes.

Available tools:

- `chance_outcomes(state)`: exact distribution.
- `chance_outcomes_bucketed(state)`: exact merge of equivalent outcomes when a
  game can justify it.
- `ChanceSampling(max_samples=K)`: optional approximate sparse sampling.
- Star1 pruning: exact alpha/beta bounds across chance outcomes when variance
  allows pruning.

Bucketing is preferred when it is exact. Sparse sampling is optional and should
be treated as approximate.

## Move Ordering

Search calls `game.move_ordering(state, actions)` through the generic hook.
Games can override it for cheaper pruning:

| Game | Typical ordering |
|---|---|
| 4 in a Row | Tactical/center-aware ordering. |
| Schotten Totten | Claims before plays, stronger frontier/card ordering. |
| Kingdomino | Draft/placement ordering by tile and board position. |
| Odin | Stronger plays before pass/keep. |

## Evaluator

At depth zero, AlphaBeta evaluates the leaf with the configured evaluator.
Default behavior uses `game.heuristic_fast` when available, otherwise
`game.heuristic`.

Heuristic values must stay inside `[-1, 1]`.

To force a custom evaluator:

```python
alphabeta_search(
    game,
    state,
    depth=3,
    evaluator=lambda g, s, p: g.heuristic(s, p),
)
```

## Imperfect Information

AlphaBeta over a true hidden state is a perfect-information relaxation. It is
not legal play by itself for hidden-information games.

Public entry points must wrap search agents through determinization for
Schotten Totten and Odin. The search then sees sampled legal worlds instead of
the true hidden state.

## Observability

Tree-search agents populate `last_search_stats()` after `select_action`.

Useful fields:

- elapsed time
- completed depth
- root value
- chosen action
- node count
- canonical metadata such as `algo`, `selector_mode`, `depth`, `max_depth`,
  `completed_depth`, `node_count`, `timed_out`, `chance_outcome_mode`, and
  `leaf_value_source`
- transposition-table stats
- raw `SearchResult` in extras when available

Search-data generation uses these stats to extract root values and per-action
values for RL.

Legacy AlphaBeta/Minimax-specific fields remain available; the canonical keys
are additive so benchmark and MCTS/IS-PUCT comparisons can read one shared
metadata surface.

## Practical Defaults

| Game type | Guidance |
|---|---|
| Deterministic small branching | AlphaBeta depth 4-6 is practical. |
| Dense chance games | Use lower depth, bucketing, or MCTS. |
| Hidden-information games | Use determinization/belief search wrappers. |
| N-player games | MaxN works but no AlphaBeta pruning; expect high cost. |

## Limitations

- MaxN does not use Star1 pruning.
- Sparse sampling is approximate.
- Low-variance chance outcomes do not prune much.
- AlphaBeta strength depends heavily on heuristic quality.
