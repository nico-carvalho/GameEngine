/*
 * 4-in-a-row (Connect 4) renderer.
 *
 * Renders a vertical grid: row 0 is the top, discs stack toward the
 * bottom. Click a legal column button or any cell in a legal column
 * to play DROP.
 */
(function (globalThis) {
    "use strict";

    class FourInARowRenderer {
        constructor(root) {
            this.root = root;
            this._data = null;
            this._ctx = null;
            this._build();
        }

        _build() {
            this.root.innerHTML = "";
            this.root.classList.add("fiar-renderer");
            this.hud = _el("div", "fiar-hud");
            this.gridWrap = _el("div", "fiar-grid-wrap");
            this.colBar = _el("div", "fiar-col-bar");
            this.legend = _el("div", "fiar-legend");
            this.root.appendChild(this.hud);
            this.root.appendChild(this.colBar);
            this.root.appendChild(this.gridWrap);
            this.root.appendChild(this.legend);
        }

        render(data, ctx) {
            this._data = data;
            this._ctx = ctx;
            this.hud.textContent = "";
            this.legend.textContent = "";
            this.colBar.textContent = "";
            this.gridWrap.textContent = "";

            const { rows, cols, grid, current_player, viewer_pid, is_game_over, winner, is_draw } = data;
            this.hud.appendChild(
                _text(
                    is_game_over
                        ? (is_draw
                            ? "Draw"
                            : `Winner: P${winner}`)
                        : `Current: P${current_player} · You are P${viewer_pid}`
                )
            );

            const legalSet = new Set();
            if (ctx.isHumanTurn && Array.isArray(ctx.legalActions)) {
                for (const la of ctx.legalActions) {
                    const c = la.raw && la.raw.column;
                    if (c !== undefined) legalSet.add(Number(c));
                }
            }

            for (let c = 0; c < cols; c++) {
                const b = _el("button", "fiar-col-btn");
                b.type = "button";
                b.textContent = String(c);
                b.dataset.col = String(c);
                if (ctx.isHumanTurn && legalSet.has(c)) {
                    b.classList.add("legal");
                    b.addEventListener("click", () => {
                        ctx.onAction({ kind: "DROP", column: c });
                    });
                } else {
                    b.disabled = true;
                }
                this.colBar.appendChild(b);
            }

            const g = _el("div", "fiar-grid");
            g.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
            for (let r = 0; r < rows; r++) {
                for (let c = 0; c < cols; c++) {
                    const cell = _el("div", "fiar-cell");
                    const v = grid[r][c];
                    if (ctx.isHumanTurn && legalSet.has(c)) {
                        cell.classList.add("legal");
                        cell.addEventListener("click", () => {
                            ctx.onAction({ kind: "DROP", column: c });
                        });
                    }
                    if (v === 1) {
                        cell.appendChild(this._disc(0, viewer_pid));
                    } else if (v === 2) {
                        cell.appendChild(this._disc(1, viewer_pid));
                    }
                    g.appendChild(cell);
                }
            }
            this.gridWrap.appendChild(g);

            this.legend.appendChild(
                _text("● P0 (red)   ● P1 (gold) — red always player 0 on board")
            );
        }

        _disc(playerId, viewerPid) {
            const d = _el("div", "fiar-disc");
            d.classList.add(`fiar-p${playerId}`);
            if (playerId === viewerPid) d.classList.add("viewer");
            return d;
        }
    }

    function _el(tag, className) {
        const el = document.createElement(tag);
        if (className) el.className = className;
        return el;
    }

    function _text(t) {
        const s = _el("span", "");
        s.textContent = t;
        return s;
    }

    globalThis.GAME_RENDERERS = globalThis.GAME_RENDERERS || {};
    globalThis.GAME_RENDERERS.four_in_a_row = FourInARowRenderer;
    globalThis.FourInARowRenderer = FourInARowRenderer;
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { FourInARowRenderer };
    }
})(typeof globalThis !== "undefined" ? globalThis : this);
