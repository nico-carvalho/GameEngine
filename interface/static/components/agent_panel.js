/*
 * Agent/setup panel component.
 *
 * Given a manifest of games and agents from the server, renders the
 * setup form inside the sidebar, validates per-game seat counts, and
 * calls ``onStart({game, players, seed, game_options})`` when the user
 * clicks "Start Game".
 */

(function (globalThis) {
    "use strict";

    class AgentPanel {
        constructor(root, {onStart}) {
            this.root = root;
            this.onStart = onStart;
            this.gameSelect = root.querySelector("#game-select");
            this.seatsContainer = root.querySelector("#seats");
            this.seedInput = root.querySelector("#seed-input");
            this.startBtn = root.querySelector("#start-btn");
            this.games = [];
            this.agents = [];
            this._seatCount = 2;
            this._attach();
        }

        setManifest({games, agents}) {
            this.games = games || [];
            this.agents = agents || [];
            this._renderGameSelect();
            this._renderSeats();
        }

        _attach() {
            this.gameSelect.addEventListener("change", () => this._renderSeats());
            this.startBtn.addEventListener("click", () => this._handleStart());
        }

        _renderGameSelect() {
            this.gameSelect.innerHTML = "";
            for (const g of this.games) {
                const opt = document.createElement("option");
                opt.value = g.key;
                opt.textContent = g.display_name;
                this.gameSelect.appendChild(opt);
            }
        }

        _renderSeats() {
            const spec = this._currentGame();
            if (!spec) return;
            this._seatCount = Math.max(spec.min_players, Math.min(spec.default_players || 2, spec.max_players));

            this.seatsContainer.innerHTML = "";
            if (spec.max_players > spec.min_players) {
                const label = document.createElement("label");
                label.innerHTML = `Player count <span class="seat-count">${this._seatCount}</span>`;
                const range = document.createElement("input");
                range.type = "range";
                range.min = String(spec.min_players);
                range.max = String(spec.max_players);
                range.value = String(this._seatCount);
                range.addEventListener("input", (ev) => {
                    this._seatCount = Number(ev.target.value);
                    label.querySelector(".seat-count").textContent = this._seatCount;
                    this._renderSeatRows();
                });
                label.appendChild(range);
                this.seatsContainer.appendChild(label);
            }
            if (spec.key === "kingdomino") {
                const label = document.createElement("label");
                label.textContent = "Kingdom size ";
                const size = document.createElement("select");
                size.dataset.gameOption = "board_size";
                size.innerHTML = '<option value="5">5×5</option><option value="7">7×7 Mighty Duel (2 players)</option>';
                label.appendChild(size);
                this.seatsContainer.appendChild(label);
            }
            this._renderSeatRows();
        }

        _renderSeatRows() {
            const existing = this.seatsContainer.querySelectorAll(".seat-row");
            for (const el of existing) el.remove();
            const game = this._currentGame();
            const agents = this._agentsForGame(game);
            const size = this.seatsContainer.querySelector('[data-game-option="board_size"]');
            if (size) {
                size.options[1].disabled = this._seatCount !== 2;
                if (this._seatCount !== 2) size.value = "5";
            }

            for (let i = 0; i < this._seatCount; i++) {
                const row = document.createElement("div");
                row.className = "seat-row";

                const lbl = document.createElement("span");
                lbl.className = "seat-label";
                lbl.textContent = `P${i}`;
                row.appendChild(lbl);

                const sel = document.createElement("select");
                sel.dataset.seatIdx = String(i);
                for (const a of agents) {
                    const opt = document.createElement("option");
                    opt.value = a.key;
                    opt.textContent = a.display_name;
                    sel.appendChild(opt);
                }
                const preferred = i === 0 ? "human" : "heuristic";
                sel.value = agents.some((a) => a.key === preferred) ? preferred : agents[0]?.key || "";
                row.appendChild(sel);

                this.seatsContainer.appendChild(row);
            }
        }

        _agentsForGame(game) {
            const key = game && game.key;
            return this.agents.filter((agent) => {
                if (!Array.isArray(agent.supported_games) || agent.supported_games.length === 0) {
                    return true;
                }
                return agent.supported_games.includes(key);
            });
        }

        _currentGame() {
            const key = this.gameSelect.value;
            return this.games.find((g) => g.key === key) || this.games[0];
        }

        _handleStart() {
            const game = this._currentGame();
            if (!game) return;
            const players = Array.from(
                this.seatsContainer.querySelectorAll("select[data-seat-idx]")
            ).map((s) => s.value);
            const seed = this.seedInput.value ? Number(this.seedInput.value) : null;
            this.onStart({
                game: game.key,
                players,
                seed: Number.isFinite(seed) ? seed : null,
                game_options: Object.fromEntries(Array.from(
                    this.seatsContainer.querySelectorAll("[data-game-option]"),
                ).map(input => [input.dataset.gameOption, Number(input.value)])),
            });
        }
    }

    globalThis.AgentPanel = AgentPanel;
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { AgentPanel };
    }
})(typeof globalThis !== "undefined" ? globalThis : this);
