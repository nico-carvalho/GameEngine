/*
 * Leaderboard display component.
 *
 * Fetches ``/api/leaderboard`` and renders the Elo ratings grouped by
 * game. Each update call re-fetches so ratings stay current after
 * recent matches.
 */

(function (globalThis) {
    "use strict";

    class Leaderboard {
        constructor(panel) {
            this.panel = panel;
            this.content = panel.querySelector("#leaderboard-content");
        }

        show() { this.panel.classList.remove("hidden"); }
        hide() { this.panel.classList.add("hidden"); }

        async refresh() {
            try {
                const resp = await fetch("/api/leaderboard");
                const data = await resp.json();
                this._render(data.leaderboard || {});
            } catch (err) {
                this.content.textContent = "Failed to load leaderboard.";
            }
        }

        _render(board) {
            this.content.innerHTML = "";
            const entries = Object.entries(board);
            if (entries.length === 0) {
                this.content.textContent = "No matches recorded yet.";
                return;
            }
            for (const [game, rows] of entries) {
                const section = document.createElement("div");
                section.className = "game-section";
                const h3 = document.createElement("h3");
                h3.textContent = game.replace(/_/g, " ");
                section.appendChild(h3);
                const tbl = document.createElement("table");
                for (const row of rows) {
                    const tr = document.createElement("tr");
                    const n = document.createElement("td");
                    n.textContent = row.label;
                    const e = document.createElement("td");
                    e.textContent = row.elo.toFixed(1);
                    const g = document.createElement("td");
                    g.textContent = `${row.wins}/${row.games_played}`;
                    tr.appendChild(n);
                    tr.appendChild(e);
                    tr.appendChild(g);
                    tbl.appendChild(tr);
                }
                section.appendChild(tbl);
                this.content.appendChild(section);
            }
        }
    }

    globalThis.Leaderboard = Leaderboard;
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { Leaderboard };
    }
})(typeof globalThis !== "undefined" ? globalThis : this);
