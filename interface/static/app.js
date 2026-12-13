/*
 * Main entry point for the game engine UI.
 *
 * Wires the shared shell components together: WebSocket client,
 * sidebar (AgentPanel, ReplayBar, Leaderboard), game area (GameShell,
 * ActionBar), and the game-over overlay.
 */

(function () {
    "use strict";

    globalThis.GAME_RENDERERS = globalThis.GAME_RENDERERS || {};

    function setConnectionStatus(state, label) {
        const el = document.getElementById("connection-status");
        el.dataset.state = state;
        el.querySelector(".label").textContent = label;
    }

    document.addEventListener("DOMContentLoaded", () => {
        const setupPanel = document.getElementById("setup-panel");
        const historyPanel = document.getElementById("history-panel");
        const leaderboardPanel = document.getElementById("leaderboard-panel");
        const actionBarEl = document.getElementById("action-bar");
        const canvasEl = document.getElementById("game-canvas");
        const newGameBtn = document.getElementById("new-game-btn");

        const actionBar = new ActionBar(actionBarEl, {
            onAction: (raw) => sendAction(raw),
        });
        const replayBar = new ReplayBar(historyPanel, {
            onUndo: () => {
                submit("undo");
            },
        });
        const leaderboard = new Leaderboard(leaderboardPanel);
        leaderboard.show();
        leaderboard.refresh();

        const shell = new GameShell({
            canvas: canvasEl,
            status: document.getElementById("game-status"),
            actionBar,
            replayBar,
            onAction: (raw) => sendAction(raw),
        });

        const panel = new AgentPanel(setupPanel, {
            onStart: (config) => {
                ws.send({type: "create_game", ...config});
            },
        });

        const wsUrl = `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;
        const ws = new GameWSClient(wsUrl);

        let currentSessionId = null;
        let ownerToken = null;

        let revision = null;
        let pending = false;
        function submit(type, action) {
            if (!currentSessionId || pending || !Number.isInteger(revision)) return;
            pending = true;
            ws.send({type, session_id: currentSessionId, revision, action});
        }
        function sendAction(raw) {
            submit("action", raw);
        }

        ws.on("__open__", () => {
            setConnectionStatus("connected", "Connected");
            if (currentSessionId) ws.send({type: "subscribe", session_id: currentSessionId, owner_token: ownerToken});
        });
        ws.on("__close__", () => setConnectionStatus("disconnected", "Disconnected"));
        ws.on("__error__", () => setConnectionStatus("error", "Connection error"));

        ws.on("hello", (msg) => {
            panel.setManifest({games: msg.games || [], agents: msg.agents || []});
        });

        ws.on("game_created", (msg) => {
            revision = null;
            currentSessionId = msg.session_id;
            ownerToken = msg.owner_token;
            replayBar.show();
            shell.reset();
        });

        ws.on("state_update", (msg) => {
            if (msg.session_id !== currentSessionId) return;
            if (revision !== null && msg.revision < revision) return;
            revision = msg.revision;
            pending = false;
            shell.handleStateUpdate(msg);
        });

        ws.on("game_over", (msg) => {
            if (msg.session_id === currentSessionId) leaderboard.refresh();
        });

        ws.on("agent_thinking", (msg) => {
            if (msg.session_id !== currentSessionId) return;
            shell.showThinking(msg.player_id, msg.label || "agent");
        });

        ws.on("error", (msg) => {
            pending = false;
            if (msg && msg.message) {
                console.error("Server error:", msg);
                alert(`Error: ${msg.message}`);
            }
        });

        newGameBtn.addEventListener("click", () => {
            document.getElementById("game-over").classList.add("hidden");
            shell.reset();
            if (currentSessionId) ws.send({type: "detach"});
            currentSessionId = null;
            ownerToken = null;
            replayBar.hide();
        });

        ws.connect();
    });
})();
