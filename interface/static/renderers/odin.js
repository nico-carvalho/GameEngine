/*
 * Odin renderer (card-climbing / shedding game).
 *
 * Layout:
 *   - Top strip: one row per player with hand size + score.
 *   - Middle: current table stack (last play on top) with combined
 *     value.
 *   - Bottom: viewer's hand; click cards to toggle them. The "Play
 *     selection" button is enabled only if the current selection is
 *     among the legal plays returned by the server.
 *
 * During the KEEP phase the pending cards are rendered instead of the
 * hand; clicking one sends a ``KEEP`` action.
 */

(function (globalThis) {
    "use strict";

    const COLOR_HEX = {
        red: "#c94c4c",
        yellow: "#d9a640",
        blue: "#4678c4",
        green: "#4ca855",
        purple: "#8b5dbf",
        orange: "#d97c2c",
        black: "#222",
    };

    class OdinRenderer {
        constructor(root) {
            this.root = root;
            this.selected = new Set();
            this._data = null;
            this._ctx = null;
            this._build();
        }

        _build() {
            this.root.innerHTML = "";
            this.root.classList.add("odin-renderer");
            this.playersEl = _el("div", "odin-players");
            this.tableEl = _el("div", "odin-table");
            this.handEl = _el("div", "odin-hand");
            this.controlsEl = _el("div", "odin-controls");
            this.root.appendChild(this.playersEl);
            this.root.appendChild(this.tableEl);
            this.root.appendChild(this.handEl);
            this.root.appendChild(this.controlsEl);
        }

        render(data, ctx) {
            if (this._data && data.turn !== this._data.turn) {
                this.selected.clear();
            }
            this._data = data;
            this._ctx = ctx;

            this._renderPlayers(data);
            this._renderTable(data);
            this._renderHand(data, ctx);
            this._renderControls(data, ctx);
        }

        _renderPlayers(data) {
            this.playersEl.innerHTML = "";
            for (const p of data.hands || []) {
                const row = _el("div", "odin-player");
                if (p.is_current) row.classList.add("current");
                if (p.is_viewer) row.classList.add("viewer");
                if (p.is_last_player) row.classList.add("last-played");
                const lbl = _el("span", "odin-player-label");
                lbl.textContent = `P${p.player_id}${p.is_viewer ? " (you)" : ""}`;
                const hand = _el("span", "odin-player-hand");
                hand.textContent = `${p.hand_size} cards`;
                const score = _el("span", "odin-player-score");
                score.textContent = `${p.score}/${data.point_limit}`;
                row.appendChild(lbl);
                row.appendChild(hand);
                row.appendChild(score);
                this.playersEl.appendChild(row);
            }
        }

        _renderTable(data) {
            this.tableEl.innerHTML = "";
            const header = _el("div", "odin-table-header");
            header.textContent =
                `Table (value ${data.table_value}, ${data.table_size} card${data.table_size === 1 ? "" : "s"}) — phase: ${data.phase}`;
            this.tableEl.appendChild(header);

            const row = _el("div", "odin-table-row");
            if ((data.table || []).length === 0) {
                const empty = _el("div", "odin-empty");
                empty.textContent = "(empty)";
                row.appendChild(empty);
            } else {
                for (const c of data.table) {
                    row.appendChild(this._renderCard(c));
                }
            }
            this.tableEl.appendChild(row);
        }

        _renderHand(data, ctx) {
            this.handEl.innerHTML = "";
            const viewer = (data.hands || []).find((h) => h.is_viewer);
            const cards = (viewer && viewer.cards) || [];

            if (data.phase === "keep" && ctx.isHumanTurn) {
                const header = _el("div", "odin-hand-header");
                header.textContent = "Pick a card to keep (reward):";
                this.handEl.appendChild(header);
                const row = _el("div", "odin-hand-row");
                for (const c of data.pending_old_cards || []) {
                    const el = this._renderCard(c, {clickable: true});
                    el.addEventListener("click", () =>
                        ctx.onAction({kind: "KEEP", card: c})
                    );
                    row.appendChild(el);
                }
                this.handEl.appendChild(row);
                return;
            }

            const header = _el("div", "odin-hand-header");
            header.textContent = `Your hand (${cards.length})`;
            this.handEl.appendChild(header);

            const row = _el("div", "odin-hand-row");
            cards.forEach((card, idx) => {
                const key = _cardKey(card);
                const selected = this.selected.has(key);
                const el = this._renderCard(card, {
                    clickable: ctx.isHumanTurn,
                    selected,
                });
                el.addEventListener("click", () => {
                    if (!ctx.isHumanTurn) return;
                    if (this.selected.has(key)) this.selected.delete(key);
                    else this.selected.add(key);
                    this.render(this._data, this._ctx);
                });
                row.appendChild(el);
            });
            this.handEl.appendChild(row);
        }

        _renderControls(data, ctx) {
            this.controlsEl.innerHTML = "";
            if (data.phase === "keep") return;

            const selectedCards = this._selectedCards(data);
            const playBtn = _el("button", "odin-btn primary");
            playBtn.textContent = `Play selection (${selectedCards.length})`;
            const legal = this._isLegalSelection(ctx, selectedCards);
            playBtn.disabled = !ctx.isHumanTurn || !legal;
            playBtn.addEventListener("click", () => {
                if (selectedCards.length === 0) return;
                ctx.onAction({kind: "PLAY", cards: selectedCards});
                this.selected.clear();
            });

            const clearBtn = _el("button", "odin-btn");
            clearBtn.textContent = "Clear";
            clearBtn.disabled = this.selected.size === 0;
            clearBtn.addEventListener("click", () => {
                this.selected.clear();
                this.render(this._data, this._ctx);
            });

            const passBtn = _el("button", "odin-btn");
            passBtn.textContent = "Pass";
            passBtn.disabled = !ctx.isHumanTurn || !this._canPass(ctx);
            passBtn.addEventListener("click", () =>
                ctx.onAction({kind: "PASS"})
            );

            this.controlsEl.appendChild(playBtn);
            this.controlsEl.appendChild(clearBtn);
            this.controlsEl.appendChild(passBtn);
        }

        _selectedCards(data) {
            const viewer = (data.hands || []).find((h) => h.is_viewer);
            const cards = (viewer && viewer.cards) || [];
            return cards.filter((c) => this.selected.has(_cardKey(c)));
        }

        _canPass(ctx) {
            return (ctx.legalActions || []).some(
                (a) => a.raw && a.raw.kind === "PASS"
            );
        }

        _isLegalSelection(ctx, cards) {
            if (cards.length === 0) return false;
            const want = cards.map(_cardKey).sort().join("|");
            for (const la of ctx.legalActions || []) {
                const raw = la.raw || {};
                if (raw.kind !== "PLAY") continue;
                const got = (raw.cards || []).map(_cardKey).sort().join("|");
                if (got === want) return true;
            }
            return false;
        }

        _renderCard(card, opts = {}) {
            const el = _el("div", "odin-card");
            el.style.background = COLOR_HEX[card.color] || "#555";
            el.textContent = String(card.value);
            el.dataset.color = card.color;
            el.dataset.value = String(card.value);
            if (opts.clickable) el.classList.add("clickable");
            if (opts.selected) el.classList.add("selected");
            return el;
        }
    }

    function _cardKey(card) {
        const idx = card.color_index != null ? card.color_index : card.color;
        return `${card.value}:${idx}`;
    }

    function _el(tag, className) {
        const el = document.createElement(tag);
        if (className) el.className = className;
        return el;
    }

    globalThis.GAME_RENDERERS = globalThis.GAME_RENDERERS || {};
    globalThis.GAME_RENDERERS.odin = OdinRenderer;
    globalThis.OdinRenderer = OdinRenderer;
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { OdinRenderer };
    }
})(typeof globalThis !== "undefined" ? globalThis : this);
