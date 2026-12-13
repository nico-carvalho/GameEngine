/*
 * Klondike solitaire renderer.
 *
 * The renderer keeps interaction shallow: click stock to draw, click a visible
 * waste/tableau card to select it, then click a foundation or tableau column.
 * Every emitted action is matched against the server-provided legal action list.
 */

(function (globalThis) {
    "use strict";

    class SolitaireRenderer {
        constructor(root) {
            this.root = root;
            this.selection = null;
            this._data = null;
            this._ctx = null;
            this._build();
        }

        _build() {
            this.root.innerHTML = "";
            this.root.classList.add("solitaire-renderer");
            this.topEl = _el("div", "solitaire-top");
            this.tableauEl = _el("div", "solitaire-tableau");
            this.metaEl = _el("div", "solitaire-meta");
            this.root.appendChild(this.topEl);
            this.root.appendChild(this.tableauEl);
            this.root.appendChild(this.metaEl);
        }

        render(data, ctx) {
            if (this._data && data.turn !== this._data.turn) {
                this.selection = null;
            }
            this._data = data;
            this._ctx = ctx;
            this._renderTop(data, ctx);
            this._renderTableau(data, ctx);
            this._renderMeta(data);
        }

        _renderTop(data, ctx) {
            this.topEl.innerHTML = "";

            const stock = _el("button", "sol-card sol-stock");
            stock.type = "button";
            stock.dataset.stockSize = String(data.stock_size || 0);
            const drawRaw = { kind: "DRAW_STOCK" };
            const resetRaw = { kind: "RESET_STOCK" };
            const stockRaw = this._isLegal(drawRaw)
                ? drawRaw
                : (this._isLegal(resetRaw) ? resetRaw : null);
            stock.textContent = data.stock_size > 0
                ? String(data.stock_size)
                : (stockRaw && stockRaw.kind === "RESET_STOCK" ? "Reset" : "");
            stock.disabled = !ctx.isHumanTurn || !stockRaw;
            stock.title = stockRaw && stockRaw.kind === "RESET_STOCK"
                ? "Recycle waste"
                : "Draw 3";
            stock.addEventListener("click", () => {
                if (stockRaw) this._emitIfLegal(stockRaw);
            });
            this.topEl.appendChild(_pileWrap("Stock", stock));

            const wasteCard = data.waste_top
                ? this._renderCard(data.waste_top, {
                    selected: this.selection && this.selection.type === "waste",
                    clickable: ctx.isHumanTurn,
                })
                : _emptySlot("Waste");
            if (data.waste_top) {
                wasteCard.addEventListener("click", () => {
                    if (!ctx.isHumanTurn) return;
                    this.selection = { type: "waste", suit: data.waste_top.suit };
                    this.render(this._data, this._ctx);
                });
            }
            this.topEl.appendChild(_pileWrap("Waste", wasteCard));

            const foundations = _el("div", "sol-foundations");
            for (const suit of ["clubs", "diamonds", "hearts", "spades"]) {
                const pile = data.foundations[suit] || {};
                const isSelected =
                    this.selection
                    && this.selection.type === "foundation"
                    && this.selection.source_suit === suit;
                const el = pile.top
                    ? this._renderCard(pile.top, {
                        selected: isSelected,
                        clickable: ctx.isHumanTurn,
                        smallLabel: String(pile.count),
                    })
                    : _emptySlot(suit[0].toUpperCase());
                el.classList.add("sol-foundation");
                el.dataset.suit = suit;
                if (ctx.isHumanTurn) {
                    el.addEventListener("click", () => {
                        const raw = this._legalFoundationRaw(suit);
                        if (raw) {
                            this._emitIfLegal(raw);
                            return;
                        }
                        if (!pile.top) return;
                        this.selection = { type: "foundation", source_suit: suit };
                        this.render(this._data, this._ctx);
                    });
                    if (this._legalFoundationRaw(suit)) {
                        el.classList.add("legal-target");
                    }
                }
                foundations.appendChild(_pileWrap(suit, el));
            }
            this.topEl.appendChild(foundations);
        }

        _renderTableau(data, ctx) {
            this.tableauEl.innerHTML = "";
            (data.tableau || []).forEach((column, colIdx) => {
                const colEl = _el("div", "sol-column");
                colEl.dataset.col = String(colIdx);
                const targetRaw = this._legalTableauRaw(colIdx);
                if (targetRaw) colEl.classList.add("legal-target");
                colEl.addEventListener("click", () => {
                    if (targetRaw) this._emitIfLegal(targetRaw);
                });

                if (column.length === 0) {
                    const empty = _emptySlot("");
                    empty.classList.add("sol-column-empty");
                    colEl.appendChild(empty);
                }

                column.forEach((entry, rowIdx) => {
                    const isSelected =
                        this.selection
                        && this.selection.type === "tableau"
                        && this.selection.source_col === colIdx
                        && rowIdx >= this.selection.start_row;
                    const cardEl = entry.face_up
                        ? this._renderCard(entry.card, {
                            selected: isSelected,
                            clickable: ctx.isHumanTurn,
                        })
                        : _hiddenCard();
                    if (targetRaw && rowIdx === column.length - 1) {
                        cardEl.classList.add("legal-target-card");
                    }
                    cardEl.style.top = `${rowIdx * 28}px`;
                    cardEl.dataset.col = String(colIdx);
                    cardEl.dataset.row = String(rowIdx);
                    if (entry.face_up) {
                        cardEl.addEventListener("click", (ev) => {
                            ev.stopPropagation();
                            if (!ctx.isHumanTurn) return;
                            if (targetRaw) {
                                this._emitIfLegal(targetRaw);
                                return;
                            }
                            this.selection = {
                                type: "tableau",
                                source_col: colIdx,
                                start_row: rowIdx,
                                count: column.length - rowIdx,
                                suit: entry.card.suit,
                            };
                            this.render(this._data, this._ctx);
                        });
                    }
                    colEl.appendChild(cardEl);
                });
                const height = Math.max(96, 92 + Math.max(0, column.length - 1) * 28);
                colEl.style.minHeight = `${height}px`;
                this.tableauEl.appendChild(colEl);
            });
        }

        _renderMeta(data) {
            const reason = data.lost_reason ? ` - ${data.lost_reason}` : "";
            this.metaEl.textContent =
                `${data.rules_variant || "unknown rules"} - Foundations ${data.foundation_count}/52 - hidden ${data.face_down_count}${reason}`;
        }

        _renderCard(card, opts = {}) {
            const el = _el("button", `sol-card ${card.color === "red" ? "red" : "black"}`);
            el.type = "button";
            el.dataset.cardId = String(card.id);
            el.dataset.rank = String(card.rank);
            el.dataset.suit = card.suit;
            el.textContent = card.label;
            if (opts.selected) el.classList.add("selected");
            if (opts.clickable) el.classList.add("clickable");
            if (opts.smallLabel) {
                const badge = _el("span", "sol-badge");
                badge.textContent = opts.smallLabel;
                el.appendChild(badge);
            }
            return el;
        }

        _legalFoundationRaw(targetSuit) {
            if (!this.selection) return null;
            if (
                targetSuit
                && this.selection.suit
                && this.selection.suit !== targetSuit
            ) {
                return null;
            }
            if (this.selection.type === "waste") {
                const raw = { kind: "WASTE_TO_FOUNDATION" };
                return this._isLegal(raw) ? raw : null;
            }
            if (this.selection.type === "tableau" && this.selection.count === 1) {
                const raw = {
                    kind: "TABLEAU_TO_FOUNDATION",
                    source_col: this.selection.source_col,
                };
                return this._isLegal(raw) ? raw : null;
            }
            if (this.selection.type === "foundation") return null;
            return null;
        }

        _legalTableauRaw(targetCol) {
            if (!this.selection) return null;
            if (this.selection.type === "waste") {
                const raw = { kind: "WASTE_TO_TABLEAU", target_col: targetCol };
                return this._isLegal(raw) ? raw : null;
            }
            if (this.selection.type === "tableau") {
                const raw = {
                    kind: "TABLEAU_TO_TABLEAU",
                    source_col: this.selection.source_col,
                    target_col: targetCol,
                    count: this.selection.count,
                };
                return this._isLegal(raw) ? raw : null;
            }
            if (this.selection.type === "foundation") {
                const raw = {
                    kind: "FOUNDATION_TO_TABLEAU",
                    source_suit: this.selection.source_suit,
                    target_col: targetCol,
                };
                return this._isLegal(raw) ? raw : null;
            }
            return null;
        }

        _emitIfLegal(raw) {
            if (!this._ctx || !this._ctx.isHumanTurn) return false;
            if (!this._isLegal(raw)) return false;
            this._ctx.onAction(raw);
            this.selection = null;
            return true;
        }

        _isLegal(raw) {
            return (this._ctx.legalActions || []).some((entry) =>
                _sameRaw(entry.raw || {}, raw)
            );
        }
    }

    function _sameRaw(a, b) {
        const keys = ["kind", "source_col", "source_suit", "target_col", "count"];
        return keys.every((key) => {
            if (a[key] === undefined && b[key] === undefined) return true;
            return String(a[key]) === String(b[key]);
        });
    }

    function _pileWrap(label, child) {
        const wrap = _el("div", "sol-pile-wrap");
        const title = _el("div", "sol-pile-label");
        title.textContent = label;
        wrap.appendChild(title);
        wrap.appendChild(child);
        return wrap;
    }

    function _hiddenCard() {
        const el = _el("div", "sol-card sol-hidden");
        el.textContent = "";
        return el;
    }

    function _emptySlot(label) {
        const el = _el("button", "sol-card sol-empty");
        el.type = "button";
        el.textContent = label || "";
        return el;
    }

    function _el(tag, className) {
        const el = document.createElement(tag);
        if (className) el.className = className;
        return el;
    }

    globalThis.GAME_RENDERERS = globalThis.GAME_RENDERERS || {};
    globalThis.GAME_RENDERERS.solitaire = SolitaireRenderer;
    globalThis.GAME_RENDERERS.solitaire_legacy = SolitaireRenderer;
    globalThis.SolitaireRenderer = SolitaireRenderer;
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { SolitaireRenderer };
    }
})(typeof globalThis !== "undefined" ? globalThis : this);
