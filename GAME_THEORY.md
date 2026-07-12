# Game Theory Alignment

This project uses a practical game interface inspired by GDL, OpenSpiel, and
extensive-form game theory. The goal is simple: every agent should be able to
play every registered game through the same public contract.

## Core Mapping

| Concept | Project API |
|---|---|
| Players | `num_players`, `min_players`, `max_players` |
| Initial state | `initial_state()` |
| Legal actions | `legal_actions(state)` |
| Apply move | `apply_action(state, action)` |
| Undo move | `undo_action(state, undo_token)` |
| Terminal state | `is_terminal(state)` |
| Rewards | `rewards(state)` |
| Chance node | `is_chance_node(state)`, `chance_outcomes(state)` |
| Direct chance sample | `sample_chance_action(state, rng)` |
| Observation | `observation(state, player_id)` |
| Tensor observation | `observation_tensor(state, player_id)` |
| Action encoding | `action_to_int`, `int_to_action`, `legal_actions_mask` |
| Information state | `information_state_key(state, player_id)` |

The interface is close enough to OpenSpiel for search/RL concepts to transfer,
but it stays Pythonic and mutable for fast apply/undo search.

## Game Types

Games declare metadata through `GameType`:

- `SEQUENTIAL`
- `PERFECT_INFORMATION`
- `IMPERFECT_INFORMATION`
- `DETERMINISTIC`
- `STOCHASTIC`
- `ZERO_SUM`
- `GENERAL_SUM`
- `COOPERATIVE`

Current games are sequential. 4 in a Row is deterministic perfect information.
Schotten Totten, Odin, and Solitaire are imperfect information. Kingdomino is
stochastic perfect information.

## Chance

Chance is explicit. A game can enter a chance phase where no player action is
legal and Nature must act.

Search and environments use:

- `chance_outcomes(state)` for exact distributions.
- `sample_chance_action(state, rng)` for fast rollout/environment sampling.
- `chance_outcomes_bucketed(state)` only for explicitly approximate search
  profiles. Stable search uses the exact distribution because superficially
  similar outcomes may change later legality, ordering, or hidden information.

## Imperfect Information

Hidden-information games must not expose private state to search agents.

Rule:

> Non-human agents playing imperfect-information games must be wrapped through
> determinization before `select_action`.

The wrapper calls `sample_determinization(state, player_id, rng)` to produce
legal worlds consistent with public information. The inner search agent never
receives the true hidden state.

Belief-aware search should use `information_state_key` and belief sampling.
Plain non-belief search over sampled worlds is useful only as a diagnostic PIMC
baseline and must be labeled non-promotion evidence.

## Action Encoding

All games expose fixed action slots for policies:

| Game | Action slots |
|---|---:|
| 4 in a Row | 7 |
| Schotten Totten | 496 |
| Kingdomino | 681 |
| Odin | 3634 |
| Solitaire | 685 |

RL currently uses this only for 4 in a Row. Future RL on hidden-information
games must validate information-state tensors and avoid hidden-state leakage.
Datasets generated with non-belief teachers on hidden-information games are
diagnostic only and must be labeled that way.

## Agent Action Policy

`legal_actions` is the rules contract and the action set consumed by generic
agents/search. The engine no longer has a game-level non-human action filter.
Pruning experiments should be explicit model/search variants, not hidden game
hooks.

The engine distinguishes action-policy modes:

| Mode | Meaning |
|---|---|
| `rules` | Raw legal actions only. |
| `filtered` | Compatibility label; currently the same full legal set as `rules`. |
| `guarded` | Full legal actions plus optional tactical `forced_action`. |
| `pruned` | Explicit search-policy subset from `search_actions`, validated as legal and never used as the rules contract. |

This distinction matters for experiments. `guarded` is a labeled tactical
shortcut and should not be confused with pure AlphaBeta/MCTS search quality.
For compatibility, plain factory keys such as `heuristic`, `alphabeta`, and
`mcts` may use guarded tactical shortcuts where games expose `forced_action`;
explicit `*_rules` aliases keep raw legal play.
Solitaire UI AlphaBeta/MCTS use `rules` actions. Solitaire heuristic in the UI
and GA heuristic candidates both use `guarded`, which is full-legal for
Solitaire because the game has no `forced_action`. Solitaire `pruned` search
actions remain explicit experiment/profile choices, not the rules contract.

## Single-Player Scoring

Single-player games are evaluated as puzzles, not as draws against an absent
opponent. A terminal reward above zero is a win; zero reward, blocked play, or
turn-cap exhaustion is a loss. This is especially important for Solitaire,
where weak generic agents can legally loop for many turns.

## Design Rules

- State mutation must support exact apply/undo.
- Observations must hide private information.
- Heuristics must return values in `[-1, 1]`.
- Chance probabilities must sum to 1.
- Search hooks must be public-information safe.
- Game-specific speed hooks are allowed only when the generic fallback remains
  correct.
- Public shortcuts such as `forced_action` are valid strength optimizations,
  but metrics must label them with `forced_action` and `selector_mode` rather
  than hiding shortcut wins as normal deep search.
- Search diagnostics should expose comparable metadata keys across algorithms
  so MCTS, AlphaBeta/Minimax, IS-PUCT, belief search, heuristics, and guarded RL
  can be compared without reading algorithm-specific fields first.

## Future Work

- Simultaneous-move games are not supported yet.
- Universal RL beyond 4IR requires per-game tensor validation and action-mask
  tests.
- Imperfect-information RL should use information-state datasets, not raw
  private states.
