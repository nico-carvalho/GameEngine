# Odin Game AI

Play six board and card games, compare search agents on the same deals, and
inspect their decisions in a browser. The Python engine shares one set of
rules across interactive play, benchmarks and training.

Agents range from random and heuristic players to AlphaBeta, MCTS,
Belief AlphaBeta and IS-PUCT. The learning tools support policy and
value training for Four-in-a-Row and Schotten Totten.

[Games](#games) · [Strategy Atlas](#strategy-atlas) · [Documentation](docs/README.md) · [Changelog](CHANGELOG.md)

## Quick start

From the repository root, use Python 3.11 or newer in a virtual environment.

```bash
python -m pip install -e ".[web]"
python -m cli.serve_ui --host 127.0.0.1 --port 8000
```

Open [the game table](http://127.0.0.1:8000), choose a game and assign a
human or an agent to each seat. You can also watch two agents play.

For terminal play, the base installation is enough. Try a game against
AlphaBeta or run a seeded match between two agents.

```bash
python -m pip install -e .
python -m cli.play_game --game four_in_a_row --players human alphabeta
python -m cli.play_game --game schotten_totten --players heuristic random --seed 42
```

In hidden-information games, the terminal shows the acting human's view.
Players sharing a terminal can still read earlier turns in its scrollback.

## Games

| Game | Players | CLI key | Rules at a glance |
|---|---:|---|---|
| Four-in-a-Row | 2 | `four_in_a_row` | Connect four pieces on a 6 × 7 grid. |
| Schotten Totten | 2 | `schotten_totten` | Build formations and claim three adjacent frontiers or five in total. |
| Kingdomino | 2–4 | `kingdomino` | Draft tiles for a 5 × 5 kingdom. Two players can also play the 7 × 7 Mighty Duel. |
| Odin | 2–6 | `odin` | Shed cards and minimize penalty points across hands. |
| Klondike Solitaire | 1 | `solitaire` | Only Kings can lead a move into an empty tableau column. |
| International Checkers | 2 | `checkers` | Play on a 10 × 10 board. When a capture is available, take the most pieces possible. |

Use `solitaire_legacy` to replay deals under the earlier rule that allows any
rank to open an empty column. Keep the variant with saved traces.

## Strategy Atlas

Run a small Four-in-a-Row experiment, then verify its recorded matches.

```bash
python -m cli.analyze_strategy run --game four_in_a_row --models random,heuristic --games 4 --no-interventions --run-id first-look
python -m cli.analyze_strategy verify first-look
```

With the server running from the same directory, open [Strategy Atlas](http://127.0.0.1:8000/analysis)
to inspect decisions and compare legal alternatives. Use a fresh run ID for
each experiment. This example produces 16 observational matches. See the
[Atlas guide](STRATEGY.md) for paired experiments and statistical limits.

## Development

The browser tests use Node.js. The [package manifest](package.json) lists
supported versions. CI uses Node.js 22.

```bash
python -m pip install -e ".[web,dev]"
npm ci
python -m pytest -q
npm test
```

For learning experiments, add the `rl` extra with `python -m pip install -e ".[rl]"`.

| Task | Guide |
|---|---|
| Add a game, agent or renderer | [Architecture](ARCHITECTURE.md) · [Browser interface](INTERFACE.md) |
| Understand hidden information and search | [Game theory](GAME_THEORY.md) · [Minimax and AlphaBeta](MINIMAX.md) |
| Compare agents or tune weights | [Benchmarking](docs/BENCHMARKS.md) |
| Train and evaluate a policy | [RL workflow](RL.md) · [Practical course](rl/RL_COURSE.md) |
| Review test coverage and release checks | [Validation](docs/VALIDATION.md) |
