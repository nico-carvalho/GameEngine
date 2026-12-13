/*
 * GameShell: common game-area controller.
 *
 * Owns the renderer lifecycle (creating/disposing the right renderer
 * per game type), the game title / turn / thinking labels, and the
 * game-over overlay. It delegates per-game visuals to whatever class
 * is registered in ``window.GAME_RENDERERS`` under the game type key.
 */

(function (globalThis) {
    "use strict";

    class GameShell {
        constructor({canvas, status, actionBar, replayBar, onAction}) {
            this.canvas = canvas;
            this.status = status;
            this.actionBar = actionBar;
            this.replayBar = replayBar;
            this.onAction = onAction;
            this._renderer = null;
            this._currentType = null;
            this._overlay = document.getElementById("game-over");
            this._overlayBody = document.getElementById("game-over-body");
            this._overlayTitle = document.getElementById("game-over-title");
            this._turnLabel = document.getElementById("turn-label");
            this._titleLabel = document.getElementById("game-title");
            this._thinkingLabel = document.getElementById("thinking-label");
        }

        handleStateUpdate(payload) {
            const data = payload.render_data || {};
            const type = data.type;
            if (type !== this._currentType) {
                this._switchRenderer(type);
            }
            const ctx = {
                onAction: (raw) => this.onAction(raw),
                isHumanTurn: payload.is_human_turn,
                legalActions: payload.legal_actions || [],
                actionSchema: payload.action_schema || {type: "none"},
                viewerPid: payload.viewer_pid,
                currentPlayer: payload.current_player,
            };
            if (this._renderer) {
                this._renderer.render(data, ctx);
            }

            this.actionBar.render(
                ctx.isHumanTurn ? (payload.legal_actions || []) : [],
                this._statusHint(payload)
            );

            this._titleLabel.textContent = this._gameTitle(data, payload);
            this._turnLabel.textContent = `Turn ${payload.turn}`;
            this._thinkingLabel.classList.add("hidden");

            if (this.replayBar) this.replayBar.render(payload.history || []);

            if (payload.is_terminal) {
                this._showGameOver(payload);
            } else {
                this._overlay.classList.add("hidden");
            }
        }

        showThinking(playerId, label) {
            this._thinkingLabel.textContent = `P${playerId} (${label}) thinking…`;
            this._thinkingLabel.classList.remove("hidden");
        }

        hideThinking() {
            this._thinkingLabel.classList.add("hidden");
        }

        reset() {
            this.canvas.innerHTML = "";
            this._renderer = null;
            this._currentType = null;
            this._titleLabel.textContent = "Pick a game to start";
            this._turnLabel.textContent = "";
            this._thinkingLabel.classList.add("hidden");
            this._overlay.classList.add("hidden");
            this.actionBar.clear();
        }

        _switchRenderer(type) {
            this.canvas.innerHTML = "";
            this.canvas.className = "game-canvas";
            if (type) this.canvas.classList.add(`game-${type}`);

            const registry = globalThis.GAME_RENDERERS || {};
            const RendererClass = registry[type];
            if (!RendererClass) {
                this.canvas.textContent = `No renderer registered for game type "${type}".`;
                this._renderer = null;
                this._currentType = type;
                return;
            }
            this._renderer = new RendererClass(this.canvas);
            this._currentType = type;
        }

        _gameTitle(data, payload) {
            if (!data || !data.type) return "Pick a game to start";
            const map = {
                four_in_a_row: "4 in a Row",
                checkers: "Checkers (International)",
                schotten_totten: "Schotten Totten",
                kingdomino: "Kingdomino",
                odin: "Odin",
                solitaire: "Solitaire",
            };
            const base = map[data.type] || data.type;
            const cp = payload.current_player;
            const suffix = cp == null ? "" : ` — P${cp} to move`;
            return `${base}${suffix}`;
        }

        _statusHint(payload) {
            if (payload.is_terminal) return "Game over.";
            if (payload.is_chance) return "Resolving chance node…";
            if (!payload.is_human_turn) {
                const pid = payload.current_player;
                const label = (payload.agents || [])[pid] || "agent";
                return `Waiting for P${pid} (${label})…`;
            }
            return "Your turn.";
        }

        _showGameOver(payload) {
            this._overlay.classList.remove("hidden");
            const winner = payload.winner;
            if (payload.num_players === 1) {
                const rewards = payload.rewards || {};
                const reward = Number(rewards[0] || rewards["0"] || 0);
                this._overlayTitle.textContent = reward > 0 ? "Won" : "Lost";
            } else {
                this._overlayTitle.textContent = winner == null
                    ? "Draw"
                    : `Player ${winner} wins!`;
            }

            this._overlayBody.innerHTML = "";
            const rewards = payload.rewards || {};
            const keys = Object.keys(rewards).sort();
            for (const pid of keys) {
                const row = document.createElement("div");
                row.textContent = `P${pid}: ${rewards[pid]}`;
                this._overlayBody.appendChild(row);
            }
        }
    }

    globalThis.GameShell = GameShell;
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { GameShell };
    }
})(typeof globalThis !== "undefined" ? globalThis : this);
