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
                if (!currentSessionId) return;
                ws.send({type: "undo", session_id: currentSessionId});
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

        function sendAction(raw) {
            if (!currentSessionId) return;
            ws.send({type: "action", session_id: currentSessionId, action: raw});
        }

        ws.on("__open__", () => setConnectionStatus("connected", "Connected"));
        ws.on("__close__", () => setConnectionStatus("disconnected", "Disconnected"));
        ws.on("__error__", () => setConnectionStatus("error", "Connection error"));

        ws.on("hello", (msg) => {
            panel.setManifest({games: msg.games || [], agents: msg.agents || []});
        });

        ws.on("game_created", (msg) => {
            currentSessionId = msg.session_id;
            replayBar.show();
            shell.reset();
        });

        ws.on("state_update", (msg) => {
            shell.handleStateUpdate(msg);
            leaderboard.refresh();
        });

        ws.on("agent_thinking", (msg) => {
            shell.showThinking(msg.player_id, msg.label || "agent");
        });

        ws.on("error", (msg) => {
            if (msg && msg.message) {
                console.error("Server error:", msg);
                alert(`Error: ${msg.message}`);
            }
        });

        newGameBtn.addEventListener("click", () => {
            document.getElementById("game-over").classList.add("hidden");
            shell.reset();
            currentSessionId = null;
        });

        ws.connect();
    });
})();
