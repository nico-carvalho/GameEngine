"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { bootstrapDom, loadScript, dispatchClick } = require("./helpers/dom");

function setupApp() {
    const ctx = bootstrapDom();
    globalThis.location = ctx.window.location;
    const fetchCalls = [];
    globalThis.fetch = async (url) => {
        fetchCalls.push(url);
        return {
            json: async () => ({ leaderboard: {} }),
        };
    };
    ctx.document.body.innerHTML = `
        <div id="connection-status" data-state="connecting"><span class="label"></span></div>
        <section id="setup-panel">
            <select id="game-select"></select>
            <div id="seats"></div>
            <input id="seed-input" />
            <button id="start-btn">Start</button>
        </section>
        <section id="history-panel" class="hidden">
            <button id="undo-btn">Undo</button>
            <ol id="history-list"></ol>
        </section>
        <section id="leaderboard-panel"><div id="leaderboard-content"></div></section>
        <div id="action-bar"></div>
        <div id="game-canvas"></div>
        <button id="new-game-btn">New Game</button>
        <div id="game-over" class="hidden">
            <h2 id="game-over-title"></h2>
            <div id="game-over-body"></div>
        </div>
        <div id="turn-label"></div>
        <div id="game-title"></div>
        <div id="thinking-label" class="hidden"></div>
        <div id="game-status"></div>
    `;

    class FakeWebSocket {
        constructor(url) {
            this.url = url;
            this.readyState = 1;
            this.sent = [];
            this.listeners = new Map();
            FakeWebSocket.instances.push(this);
        }

        addEventListener(type, listener) {
            if (!this.listeners.has(type)) this.listeners.set(type, []);
            this.listeners.get(type).push(listener);
        }

        send(raw) {
            this.sent.push(JSON.parse(raw));
        }

        emit(type, payload) {
            for (const listener of this.listeners.get(type) || []) {
                listener(payload);
            }
        }

        message(payload) {
            this.emit("message", { data: JSON.stringify(payload) });
        }
    }
    FakeWebSocket.instances = [];
    globalThis.WebSocket = FakeWebSocket;

    loadScript("components/ws_client.js");
    loadScript("components/action_bar.js");
    loadScript("components/replay_bar.js");
    loadScript("components/leaderboard.js");
    loadScript("components/agent_panel.js");
    loadScript("components/game_shell.js");
    loadScript("app.js");
    ctx.document.dispatchEvent(new ctx.window.Event("DOMContentLoaded"));

    const socket = FakeWebSocket.instances[0];
    socket.emit("open", {});
    socket.message({
        type: "hello",
        games: [{ key: "four_in_a_row", display_name: "4 in a Row", min_players: 2, max_players: 2, default_players: 2 }],
        agents: [{ key: "human", display_name: "Human", is_human: true, supported_games: null }],
    });
    return { ...ctx, socket, fetchCalls };
}

test("shared Python WebSocket examples drive actions, privacy and game over", () => {
    const examples = require("../fixtures/websocket-v1.json");
    const { document, socket, fetchCalls } = setupApp();
    const session_id = "fixture";
    function send(event) {
        socket.message({session_id, ...event, future_field: true});
    }
    send({type: "game_created"});
    send(examples.owner);
    dispatchClick(document.querySelector('#action-bar button[data-kind="DROP"]'));
    assert.deepEqual(socket.sent.at(-1), {
        type: "action", session_id, revision: 0, action: {kind: "DROP", column: 0},
    });
    send(examples.spectator);
    assert.equal(document.querySelectorAll("#action-bar button").length, 0);
    send(examples.chance);
    assert.match(document.querySelector("#action-bar").textContent, /Resolving chance/);
    send(examples.terminal);
    send(examples.over);
    assert.equal(document.querySelector("#game-over-title").textContent, "Player 0 wins!");
    assert.equal(fetchCalls.length, 2);
});

test("Undo message includes active session id", () => {
    const { document, socket } = setupApp();
    socket.message({
        type: "game_created",
        session_id: "session-123",
        game: "four_in_a_row",
        num_players: 2,
        viewer_pid: 0,
        agents: ["human", "human"],
    });

    socket.message({type:"state_update", session_id:"session-123", revision:7,turn:1});
    const before = socket.sent.length;
    dispatchClick(document.querySelector("#undo-btn"));
    dispatchClick(document.querySelector("#undo-btn"));
    assert.equal(socket.sent.length, before+1);

    assert.deepEqual(socket.sent.at(-1), {
        type: "undo", revision: 7,
        session_id: "session-123",
    });
});

test("Agent thinking message uses protocol label field", () => {
    const { document, socket } = setupApp();

    socket.message({ type: "game_created", session_id: "active" });
    socket.message({ type: "agent_thinking", session_id: "active", player_id: 1, label: "MCTS" });

    assert.match(document.querySelector("#thinking-label").textContent, /MCTS/);
});

test("Leaderboard refreshes at game over, not on every state update", () => {
    const { socket, fetchCalls } = setupApp();
    assert.equal(fetchCalls.length, 1);

    socket.message({ type: "game_created", session_id: "session-123" });
    socket.message({ type: "game_over", session_id: "session-123" });

    assert.equal(fetchCalls.length, 2);
});

test("A late message from the previous session cannot replace the active board", () => {
    const { document, socket, fetchCalls } = setupApp();
    socket.message({ type: "game_created", session_id: "old" });
    socket.message({ type: "game_created", session_id: "new" });
    socket.message({ type: "state_update", session_id: "new", turn: 1 });
    socket.message({ type: "state_update", session_id: "old", turn: 77, is_terminal: true });
    socket.message({ type: "agent_thinking", session_id: "old", player_id: 1 });
    socket.message({ type: "game_over", session_id: "old" });
    assert.equal(document.querySelector("#turn-label").textContent, "Turn 1");
    assert.ok(document.querySelector("#game-over").classList.contains("hidden"));
    assert.ok(document.querySelector("#thinking-label").classList.contains("hidden"));
    assert.equal(fetchCalls.length, 1);
});
