# Game Engine — Game Theory & AI Experiments

A Python engine for building board and card games, testing decision algorithms
and training agents. Define the rules once, then use the same game in the
browser, a tournament, a benchmark or a training run.

The goal is to make games, agents and clients interchangeable through a shared
interface grounded in **extensive-form game theory**. A game defines what each
player can observe and do. An agent chooses a move. The engine resolves chance
events and reports the outcome for each player.

[Quick start](#quick-start) · [Games](#games) · [Agents](#agents) · [Tournaments and Elo](#tournaments-and-elo) · [Benchmarks](#benchmarks) · [Training and arena](#training-and-arena) · [Strategy Atlas](#strategy-atlas) · [Repository map](#repository-map)

## Quick start

Use Python 3.11 or newer in a virtual environment. Run the commands from the
repository root. The Python distribution is named `game-theory-ai-agent`.
Installation adds the [`gt-*` commands](pyproject.toml) to the active
environment. For example, `gt-play` runs the same code as `python -m cli.play_game`.

### Play in the browser

```bash
python -m pip install -e ".[web]"
gt-serve-ui --host 127.0.0.1 --port 8000
```

Open [the game table](http://127.0.0.1:8000), pick a game and assign a human
or an agent to each seat. To watch a match, assign agents to every seat.

### Play in the terminal

The base installation is enough for search agents and tournaments. Challenge
AlphaBeta or watch a seeded match between two agents.

```bash
python -m pip install -e .
gt-play --game four_in_a_row --players human alphabeta
gt-play --game schotten_totten --players heuristic random --seed 42
```

For games with hidden information, the terminal shows the acting player's
view. Players sharing a terminal can still read earlier turns in its scrollback.

## Games

| Game | Players | CLI key | What makes the decision interesting? |
|---|---:|---|---|
| Four-in-a-Row | 2 | `four_in_a_row` | Create two winning threats while blocking the opponent on a 6 × 7 grid. |
| International Checkers | 2 | `checkers` | Compare capture sequences on a 10 × 10 board under the maximum-capture rule. |
| Schotten Totten | 2 | `schotten_totten` | Commit cards across nine frontiers while estimating the opponent's hidden hand. |
| Kingdomino | 2–4 | `kingdomino` | Balance tile placement against draft order and an unknown supply of future tiles. |
| Odin | 2–6 | `odin` | Shed cards while limiting penalty points across hands. |
| Klondike Solitaire | 1 | `solitaire` | Decide when to expose hidden cards and when to free a column for a King. |

Kingdomino also supports the two-player 7 × 7 Mighty Duel. Use
`solitaire_legacy` to replay older deals where any rank could open an empty
column. Record the variant when comparing results.

## Agents

| Approach | Agent keys | How it chooses a move |
|---|---|---|
| Human and baseline | `human`, `random` | Accept player input or sample a legal action. |
| Heuristic | `heuristic` | Evaluate positions with game-specific weights. |
| Minimax and AlphaBeta | `alphabeta` | Explore replies and prune branches that cannot change the two-player minimax decision. |
| Monte Carlo tree search | `mcts`, `mcts_trunc_8_fast` | Estimate action values through repeated simulations. |
| Belief AlphaBeta | `belief_alphabeta` | Evaluate moves across possible hidden states. |
| Information-set search | `is_puct`, `is_puct_fast` | Share search statistics across states the acting player cannot distinguish. |

See the [model catalog](agents/model_catalog.py) for public keys and
[search guide](MINIMAX.md) for multiplayer search and pruning.

### What can an agent see?

In Four-in-a-Row, both players see the whole board. In Schotten Totten, a
player knows their own hand and the cards on the table. Several different
opponent hands can produce that same observation.

For imperfect-information games, the match runner and browser call
[`wrap_if_imperfect`](agents/determinization.py) for each seat. The wrapper
samples worlds consistent with the acting player's information. Belief
AlphaBeta and both IS-PUCT models sample internally. Humans see their own
view of the game. The [game theory guide](GAME_THEORY.md)
explains information sets, chance nodes, rewards and the limits of sampling.

## Tournaments and Elo

Each game has the same eight computer opponents as the browser. The
[playing profiles](ARCHITECTURE.md#playing-profiles) also apply in the
terminal, arena and both tournament modes. Hidden-information searches
can take longer than in older tournaments.

Use `gt-arena` for a series without Elo or log updates. The first name is the
candidate. Each round moves the candidate to the next seat and fills the
remaining seats with independent copies of the opponent. In either
Solitaire variant the two players solve the same deal separately. A round
where either player hits the game's turn cap remains an attempt and earns
neither side a win or a draw.

```bash
gt-arena --game four_in_a_row --agents human alphabeta --games 1 --seed 19
gt-arena --game solitaire --agents heuristic random --games 1 --seed 19
```

Use one `human` at most. In a game with more than two seats, place the
human first in the arena. Use sequential mode for interactive tournaments.
After updating an existing checkout, reinstall the package for `gt-arena`
or run `python -m cli.run_arena` directly.

Run a round robin with three agents. Each pair plays four games in each
seating order, for 24 games in total. The tournament updates the local Elo
ratings in `logs/leaderboard.json`.

```bash
gt-tournament --game four_in_a_row --agents random heuristic alphabeta --games 4 --seed 42
python -m cli.show_leaderboard --game four_in_a_row
```

The first command below lets you play once in each seat. The second runs
a computer-only tournament with two workers.

```bash
gt-tournament --game four_in_a_row --agents human heuristic --games 1 --seed 19
gt-tournament --game four_in_a_row --agents heuristic random --games 1 --seed 19 --parallel --workers 2
```

Elo tracks relative performance against the opponents in that game's pool.
Only eligible two-player games affect standings. Self-play records the
game count and leaves the rating unchanged. A short tournament is useful
for checking the setup. Use controlled comparisons
to decide whether a change improved an agent.

## Benchmarks

Does a stronger search justify its extra time per move? Compare agents on
the same openings, rotate seats and record both playing strength and latency.

```bash
python -m cli.score_agents --game four_in_a_row --candidate heuristic --opponents random mcts_trunc_8_fast --suite smoke --profile tiny --opening-suite standard --games-per-opponent 1 --seed 123 --output-json artifacts/heuristic-4ir-smoke.json
```

The `tiny` profile checks the scoring pipeline. For a strength estimate, use
independent seeds, comparable search budgets and enough games to measure
uncertainty. Review incomplete games alongside rewards and move times.

The [benchmark guide](docs/BENCHMARKS.md) covers paired comparisons,
multiplayer seat rotation, profiling and evolutionary tuning of heuristic weights.

## Training and arena

The learning tools support a convolutional network for **Four-in-a-Row** and
a multilayer perceptron for **Schotten Totten**. Both learn from positions
labelled by a search agent. Install PyTorch through the optional `rl` extra.

Generate a small teaching dataset with AlphaBeta and train for one epoch.
In a sample run, two games produced 70 positions. Mirroring the board doubled
the training set to 140 examples.

```bash
python -m pip install -e ".[rl]"
gt-generate-search-data --game four_in_a_row --teacher alphabeta --teacher-depth 2 --games 2 --seed 42 --out artifacts/tutorial/positions.jsonl
gt-train-search-policy --game four_in_a_row --data artifacts/tutorial/positions.jsonl --epochs 1 --seed 42 --checkpoint-dir checkpoints/tutorial
```

This example checks that data generation and training work together.
For evaluation, keep validation positions and their mirror images separate
from training data. Reserve a final set for the selected checkpoint.

The [learning arena](rl/learn/alphazero/arena.py) pits a candidate against
an incumbent. It checks that every game finished cleanly and that the candidate
reached the configured win rate. Passing this trial leaves the public model
catalog unchanged. See the [learning workflow](RL.md) for checkpoint evaluation,
self-play and promotion criteria.

## Strategy Atlas

Which moves explain a difference in results? Record a small experiment and
verify the matches before inspecting decisions in the browser.

```bash
gt-strategy run --game four_in_a_row --models random,heuristic --games 4 --no-interventions --run-id first-look
gt-strategy verify first-look
```

Start the web server from the same directory and open
[Strategy Atlas](http://127.0.0.1:8000/analysis). This example records 16
observational matches. Choose a fresh run ID each time. The
[Atlas guide](STRATEGY.md) explains how paired experiments test what happens
when an agent takes a different legal action.

## Connect a game, agent or client

| Extension | Where to start | What to implement |
|---|---|---|
| Game | [Game interface](engine/game/base.py) · [Registry](games/registry.py) | Define states, legal moves, apply/undo, observations, chance and rewards. Register a game key. |
| Agent | [Agent interface](agents/base.py) · [Factory](agents/factory.py) · [Catalog](agents/model_catalog.py) | Implement `select_action(game, state)`, then register the model and its construction options. |
| Browser client | [Server](interface/server.py) · [Protocol](interface/protocol.py) | Connect to `/ws`, render the player's view and send actions back to the session. |

Keep the rules in the game implementation. A renderer displays legal moves
and a search algorithm explores them through the same public methods.
See [Architecture](ARCHITECTURE.md) and [Browser interface](INTERFACE.md)
for extension examples and session behavior.

## Repository map

| Path | Responsibility |
|---|---|
| [`engine/`](engine/) | Game contracts, match execution, chance, seeds and typed errors |
| [`games/`](games/) | Rules, state, observations and heuristics for each game |
| [`agents/`](agents/) · [`algorithms/`](algorithms/) | Player policies, search algorithms and evolutionary optimization |
| [`experiments/`](experiments/) | Arena, tournaments, parallel workers, Elo, scoring, paired benchmarks and profiling |
| [`rl/`](rl/) | [Learning capabilities](RL.md#runtime-capabilities), datasets, training, arena matches and checkpoint evaluation |
| [`strategy/`](strategy/) | Decision traces, interventions and analysis for Strategy Atlas |
| [`cli/`](cli/) · [`interface/`](interface/) | Terminal commands, FastAPI sessions, WebSockets and browser renderers |
| [`configs/`](configs/) · [`tests/`](tests/) | Tuned configurations and Python/JavaScript regression tests |

## Development

Use Node.js 22.13 or later in the 22.x series for browser tests.
See [package.json](package.json) for other supported versions.
Install the `rl` extra to run the optional PyTorch tests.

```bash
python -m pip install -e ".[web,dev]"
npm ci
ruff check .
ruff format --check .
python -m pytest -q
npm run check:js
npm test
```

For end-to-end testing against the Python server, follow the
[Playwright setup](docs/VALIDATION.md#three-independent-test-levels) and run
`npm run test:e2e`.

[Documentation index](docs/README.md) · [Validation](docs/VALIDATION.md) · [Practical RL course](rl/RL_COURSE.md) · [Changelog](CHANGELOG.md)
