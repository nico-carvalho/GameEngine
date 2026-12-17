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

All six game families are sequential. The [registry](games/registry.py)
exposes seven keys because Klondike has two rule variants.
Four-in-a-Row and International Checkers
are deterministic games of perfect information. Schotten Totten, Odin,
Klondike and Kingdomino involve hidden information. In Kingdomino, players
see the boards and draft rows while the future stack and removed tiles
remain hidden.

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

An agent's choice must depend only on information available to the acting
player, including their own hand. [`wrap_if_imperfect`](agents/determinization.py)
applies perfect-information Monte Carlo (PIMC) to ordinary agents.
It calls `sample_determinization(state, player_id, rng)` to construct possible
worlds consistent with that player's observations and combines their votes.

Belief AlphaBeta samples internally. Both IS-PUCT variants also sample
internally and share search statistics by information set. These agents
bypass the outer wrapper. See [playing profiles](ARCHITECTURE.md#playing-profiles)
for the sampling budgets and [RL](RL.md) for teacher eligibility.

## Action Encoding

All games expose fixed action slots for policies:

| Game | Action slots |
|---|---:|
| 4 in a Row | 7 |
| Schotten Totten | 496 |
| Kingdomino | 681 |
| Odin | 3634 |
| Solitaire (each variant) | 685 |
| Checkers (international) | 2500 |

Four-in-a-Row and Schotten Totten have game-specific learners. For
hidden-information games, the observation must respect the acting player's
information boundary. Data from non-belief teachers in these games is
diagnostic only.

## Agent Action Policy

`legal_actions` is the rules contract and the action set consumed by generic
agents/search. The engine no longer has a game-level non-human action filter.
Pruning experiments should be explicit model/search variants, not hidden game
hooks.

The engine distinguishes action-policy modes:

| Mode | Meaning |
|---|---|
| `rules` | Raw legal actions only. |
| `filtered` | Keep one representative per exact future-equivalence class when the game supplies a key. |
| `guarded` | Check the optional tactical `forced_action` and preserve it when reducing equivalent moves. |
| `pruned` | Validate the subset supplied by `search_actions`, fall back to all legal moves for an empty subset, then reduce exact equivalents. |

The [playing profiles](ARCHITECTURE.md#playing-profiles) use `rules` for
ordinary AlphaBeta and `guarded` for the heuristic and fast MCTS. Standard
MCTS uses `guarded` except on both Klondike variants, where it uses `rules`.
Klondike supplies no forced move or equivalence reduction, so `guarded`
also retains every legal action there. Record the [action policy](engine/action_policy.py)
explicitly when comparing tactical shortcuts with unassisted search.

## Single-Player Scoring

In Klondike, a positive reward means the puzzle was solved. A clean
zero-reward ending counts as a loss. The [match viewer](visualization/match_viewer.py)
excludes aborted games from its displayed win rate. The arena and tournament
count attempts in the denominator and award no win for a cutoff. The
[scorecard](experiments/scoring_runner.py) records cutoffs as descriptive
losses and excludes them from promotion evidence.

In multiplayer scoring, only seats tied for the highest reward receive draw
credit. A unique leader wins. Strategy Atlas reports win share separately
from game-specific quantities such as territory scores and penalty points.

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

## State and evidence compatibility

Exact state keys must preserve future rule behavior, including repetition
history and draw clocks in Checkers. Observations must distinguish public
decision context such as Kingdomino's active tile and draft rows. Within a
state, every legal action must round-trip through its integer encoding.

Rules, observations and action codecs have independent versions. A fixed
mask width alone cannot establish compatibility. See [training data](RL.md#dataset-and-checkpoint-compatibility)
and [campaign compatibility](STRATEGY.md#campaign-compatibility-and-confirmation)
for the checks applied to stored data.

### Odin rule and belief scope

The implemented variant automatically finishes a uniform hand when its
owner leads the round. A responder with a uniform hand still follows the
ordinary response rules. The acting player's belief samples have equal
weight. The pressure adjustment only applies to nonacting observers.
