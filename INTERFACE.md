# Browser interface

Start the local server with `python -m cli.serve_ui --host 127.0.0.1 --port 8000`
after [installing the web extra](README.md#quick-start). Open the
[game table](http://127.0.0.1:8000) for live play or
[Strategy Atlas](http://127.0.0.1:8000/analysis) for saved campaigns.

## Live games

The browser owns setup, interaction and display. Python owns the rules,
turn order, hidden information and move validation.

| Component | Responsibility |
|---|---|
| [Server](interface/server.py) | FastAPI routes, WebSocket messages, ownership and per-viewer delivery |
| [Game manager](interface/game_manager.py) | Session lifecycle and worker pool |
| [Game session](interface/game_session.py) | Current state, legal moves, history, Undo and agent turns |
| [Registry](interface/registry.py) | Available games, adapters and agent factories |
| [Adapters](interface/adapters/) | Viewer-specific data and action decoding |
| [Renderers](interface/static/renderers/) | Drawing, selection and interaction |

### Ownership and reconnects

Creating a game returns an `owner_token`. The client keeps it in memory and
sends it when reconnecting. A page refresh returns to setup. Subscribers
without the token receive public state and redacted history. They cannot see
private hands, submit moves or undo turns.

The session advances independently of a connection. Each move triggers an
action log entry and a state update. Joining a finished game returns its final
state without sending everyone another game-over event.

A controller sends the integer `revision` from its latest state update
with each `action` or `undo`, along with the session ID. Missing, stale
and duplicate commands are refused. The client waits for a new state
before submitting again. Reload older tabs when updating the server.

After the last listener leaves, the manager retains the game for 120
seconds by default. Reconnecting cancels expiry. A slow listener can
time out independently. A spectator receives only public state and
history. In Checkers, a shared destination presents the full legal
capture routes for selection.

### Undo and AI turns

In a game with humans, Undo returns to the previous human decision. An AI
opening alone gives the human nothing to undo. In an all-agent game, Undo
returns to the last agent decision.

Undo restores the decision position. Replaying a move can draw a different
private card because Undo does not rewind the random stream.

An agent searches a clone of the position. The session checks the revision,
seat and agent before starting work and before accepting its result. Undo
or closing the game invalidates outstanding work. A worker can finish after
cancellation, so the session waits before resetting or reusing its agent.

The state message identifies the seed scheme as `browser.v1`. Each seat has
separate random streams for the agent and hidden-world sampling. Older traces
without this identifier can produce different moves from the same seed.

### Agent budgets

The browser lists the human, random, heuristic and search options from the
[model catalog](agents/model_catalog.py). Its [playing profiles](ARCHITECTURE.md#playing-profiles)
also drive `gt-play`, `gt-arena` and `gt-tournament`. A human seat receives the
actor view and legal actions. Use the [RL workflow](RL.md) to evaluate neural
checkpoints.

Solitaire AlphaBeta samples four hidden worlds. The 25 ms target applies to
each inner search. An operation already in progress may finish after the
deadline. See the [latency study](docs/reports/release-followup-2026-10-01.md)
for measurements and limitations.

## Adding a renderer

1. Implement [GameViewAdapter](interface/view_adapter.py) and register the
   adapter in `interface/registry.py`.
2. Return JSON from `render_data(game, state, viewer_pid)`. Include a `type`
   matching the renderer and restrict hidden information to the viewer.
3. Describe the picker with `action_schema(game, state)`. Decode its payload
   with `encode_action(state, raw_action)`. The session validates the result
   against the live game's legal moves.
4. Implement the renderer under `interface/static/renderers/`. Use the
   supplied actions for highlights and send selections through the shell.
5. Test action encoding, hidden hands, spectator views and game-specific
   interactions. Follow the [browser checklist](docs/VALIDATION.md#game-ui).

## Atlas reads and exports

`GET /api/strategy/runs/{run_id}` returns the archived campaign. The optional
`player_count`, `model`, `profile` and `phase` parameters select an exploratory
view. The response identifies the selection in `filter_scope` and labels any
retained full-campaign summary with `summary_scope`.

Changing the selected run resets its filters. A pending or failed request
disables export and printing. Late responses cannot overwrite a newer
selection. JSON, CSV and print use the accepted view.

Historical campaigns retain their recorded decisions and previously assigned
claim status. The server checks version support before reanalysis, replay or
comparison. See [campaign compatibility](STRATEGY.md#campaign-compatibility-and-confirmation).
