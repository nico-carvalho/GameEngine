# Roadmap

The [validation report](docs/VALIDATION.md) records the current test results
and historical comparisons. The items below are open questions. Each needs
a measurable result before it can justify a change to the defaults.

## Playing strength

| Game | Next experiment | What to measure |
|---|---|---|
| Klondike | Compare AlphaBeta and fast MCTS on the same unseen deals, separately for classic and legacy rules. | Completion rate, repetitions, turn caps, search work and decision latency. |
| Kingdomino | Test pending tile placement, competition between two kings and next-round draft order independently. | Paired rewards against fixed opponents at two, three and four players. |
| Odin | Repeat the [two-player experiments](docs/reports/odin-solution-experiments-2026-10-01.md) with other budgets, player counts and opponents. | Seat-balanced rewards, independent deal counts and uncertainty by player count. |
| Checkers | Profile capture generation before revisiting the [previous optimization](docs/reports/performance-followup-2026-09-30.md). | Exact move agreement and timing against a threshold chosen before the trial. |

Use the [benchmark recipes](docs/BENCHMARKS.md) to freeze configurations,
opponents, seeds and budgets. Keep exploratory deals separate from confirmation.
A repeated position in Solitaire establishes the outcome of that playthrough.
It leaves the deal's solvability open.

## Browser and Strategy Atlas

- Check narrow screens, native print preview and chart rendering with the
  [browser checklist](docs/VALIDATION.md#strategy-atlas).
- Trace a claim from a filtered map to a recorded decision. Check that the run,
  player count, model, phase and independent sample count remain visible in exports.
- Exercise recovery after a failed request and a reconnect during an AI turn
  across hidden-information games.

## Learning

Continue the [supervised learning workflow](RL.md) with a fixed comparison
budget. Compare confidence weighting and ranking losses independently. Keep
the final tactical corpus separate from training and checkpoint selection.
Consider neural MCTS self-play after the policy meets the documented entry criteria.
