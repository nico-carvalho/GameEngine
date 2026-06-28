# Visual Interface

The browser UI uses a shared shell plus per-game renderers. The shell owns game
setup, agent selection, WebSocket transport, turn flow, history, and replay.
Each game only owns state serialization and visual interaction.

## Architecture

```text
Browser
  -> shared app shell
  -> game renderer
  -> WebSocket
Python backend
  -> interface/game_session.py
  -> Environment
  -> Game + agents
```

Key paths:

| Path | Purpose |
|---|---|
| `interface/server.py` | FastAPI app and routes. |
| `interface/game_session.py` | One live game session. |
| `interface/adapters/` | Python state-to-JSON adapters. |
| `interface/static/` | App shell, renderers, styles. |
| `interface/templates/` | HTML entry point. |
| `interface/registry.py` | UI-exposed game/agent choices. |

## Why This Shape

Fully generic text rendering is not enough for spatial/card games. Fully custom
apps per game duplicate setup, agents, replay, and network code. The shared
shell plus renderer model keeps the common platform in one place while letting
each game render properly.

## Backend Adapter Contract

Each game exposes a `GameViewAdapter` that converts internal state into public,
renderer-friendly JSON and decodes browser actions back into game actions.

Required responsibilities:

- `render_data(game, state, viewer_pid)`: JSON-safe public view.
- `action_schema(game, state, viewer_pid)`: frontend action affordances.
- `encode_action(raw_action)`: browser JSON to engine action.

Adapters must respect hidden information. They may show the viewer's private
hand, but not opponent hands or deck order. Adapters should decode browser
payloads; the active `GameSession` validates decoded actions against the live
game instance, so adapters should avoid constructing separate game objects for
rule checks.

## Frontend Renderer Contract

Each renderer receives:

- Render data from the adapter.
- Legal/action schema.
- A callback for selected actions.

Renderer responsibilities:

- Draw the current state.
- Highlight legal interactions.
- Convert clicks/selection into schema-compatible JSON actions.
- Avoid embedding game rules that belong in Python.

## Current UI Agent Policy

- 4 in a Row exposes `rl` only when a checkpoint exists.
- `rl_tactical_guarded` is diagnostic and not a normal UI choice.
- Deprecated `rl_forced` should not appear in the UI.
- Expensive/experimental search keys should stay out of routine UI lists unless
  validated for the target game.

## Per-Game Rendering Notes

| Game | Main view |
|---|---|
| 4 in a Row | 6x7 grid with column actions. |
| Schotten Totten | Nine frontiers, visible own hand, hidden opponent hand size. |
| Kingdomino | Draft row plus player boards and placement preview. |
| Odin | Scores, table cards, hand selection, pass/play controls. |
| Solitaire | Stock, waste, foundations, and seven tableau columns. |

Solitaire foundation targets are highlighted only for the selected card's suit;
Python legal actions remain authoritative.

## Adding a Renderer

1. Add or update the Python adapter in `interface/adapters/`.
2. Register the adapter.
3. Add a JS renderer under `interface/static/renderers/`.
4. Add focused CSS under `interface/static/style/games/` if needed.
5. Add renderer tests for legal action display and action encoding.
6. Confirm hidden information is not serialized.

## Run

```bash
python -m cli.serve_ui --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000`.
