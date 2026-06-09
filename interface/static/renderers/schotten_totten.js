/*
 * Schotten Totten renderer.
 *
 * Layout (top → bottom):
 *   - Opponent hand (count only) + opponent's claim count.
 *   - Row of 9 frontiers: for each, opponent side cards, claim marker,
 *     viewer side cards.
 *   - Viewer hand with clickable clan cards.
 *   - Info strip with deck size + claim counts.
 *
 * Interaction:
 *   Click a hand card to select it (or deselect it). While a card is
 *   selected, clicking any frontier issues a ``PLAY`` action. With no
 *   card selected, clicking a frontier tries to ``CLAIM`` it (the
 *   server validates legality). Double clicking or clicking the board
 *   outside any frontier clears the selection.
 */

(function (globalThis) {
    "use strict";

    const CLAN_COLORS = {
        red: "#c94c4c",
        blue: "#4678c4",
        green: "#4ca855",
        yellow: "#d9a640",
        purple: "#8b5dbf",
        orange: "#d97c2c",
    };

    class SchottenTottenRenderer {
        constructor(root) {
            this.root = root;
            this.selectedCardIdx = null;
            this._ctx = null;
            this._data = null;
            this._build();
        }

        _build() {
            this.root.innerHTML = "";
            this.root.classList.add("st-renderer");

            this.opponentInfoEl = _el("div", "st-opponent-info");
            this.frontiersEl = _el("div", "st-frontiers");
            this.handEl = _el("div", "st-hand");
            this.infoEl = _el("div", "st-info");

            this.root.appendChild(this.opponentInfoEl);
            this.root.appendChild(this.frontiersEl);
            this.root.appendChild(this.handEl);
            this.root.appendChild(this.infoEl);

            this.root.addEventListener("click", (ev) => {
                if (ev.target === this.root) this.selectedCardIdx = null;
            });
        }

        render(data, ctx) {
            this._data = data;
            this._ctx = ctx;
            const viewer = data.viewer_pid;
            const opp = data.opponent_pid;

            this.opponentInfoEl.innerHTML = "";
            const oppHeader = _el("div", "st-opponent-header");
            oppHeader.textContent = `Opponent (P${opp}) — hand: ${data.opponent_hand_size}`;
            const oppClaims = _el("div", "st-claims");
            oppClaims.textContent = `Claims: ${data.claimed_counts[opp] || 0}`;
            this.opponentInfoEl.appendChild(oppHeader);
            this.opponentInfoEl.appendChild(oppClaims);

            this.frontiersEl.innerHTML = "";
            for (const frontier of data.frontiers) {
                this.frontiersEl.appendChild(this._renderFrontier(frontier, ctx));
            }

            this.handEl.innerHTML = "";
            const handHeader = _el("div", "st-hand-header");
            handHeader.textContent = `Your hand (P${viewer}) — claims: ${data.claimed_counts[viewer] || 0}`;
            this.handEl.appendChild(handHeader);
            const handRow = _el("div", "st-hand-row");
            const canPlay = ctx.isHumanTurn && !data.claim_pending;
            data.hand.forEach((card, idx) => {
                const cardEl = this._renderCard(card, {
                    clickable: canPlay,
                    selected: idx === this.selectedCardIdx,
                });
                cardEl.addEventListener("click", (ev) => {
                    ev.stopPropagation();
                    if (!canPlay) return;
                    this.selectedCardIdx =
                        this.selectedCardIdx === idx ? null : idx;
                    this.render(this._data, this._ctx);
                });
                handRow.appendChild(cardEl);
            });
            this.handEl.appendChild(handRow);

            this.infoEl.innerHTML = "";
            this.infoEl.textContent =
                `Deck: ${data.deck_size} · Turn: ${data.turn}` +
                (data.winner !== null && data.winner !== undefined
                    ? ` · Winner: P${data.winner}`
                    : "");
        }

        _renderFrontier(frontier, ctx) {
            const viewerPid = this._data.viewer_pid;
            const oppPid = this._data.opponent_pid;

            const wrap = _el("div", "st-frontier");
            if (frontier.claimed_by !== null && frontier.claimed_by !== undefined) {
                wrap.classList.add(`claimed-by-${frontier.claimed_by}`);
            }

            const oppRow = _el("div", "st-side st-side-opponent");
            for (const c of frontier.sides.opponent) {
                oppRow.appendChild(this._renderCard(c, {small: true}));
            }
            wrap.appendChild(oppRow);

            const marker = _el("div", "st-marker");
            marker.textContent = `F${frontier.index}`;
            if (frontier.claimed_by === viewerPid) marker.textContent += " ★(you)";
            else if (frontier.claimed_by === oppPid) marker.textContent += " ★(opp)";
            wrap.appendChild(marker);

            const viewerRow = _el("div", "st-side st-side-viewer");
            for (const c of frontier.sides.viewer) {
                viewerRow.appendChild(this._renderCard(c, {small: true}));
            }
            wrap.appendChild(viewerRow);

            if (ctx.isHumanTurn) {
                wrap.addEventListener("click", (ev) => {
                    ev.stopPropagation();
                    if (this.selectedCardIdx !== null) {
                        ctx.onAction({
                            kind: "PLAY",
                            card_idx: this.selectedCardIdx,
                            frontier_idx: frontier.index,
                        });
                        this.selectedCardIdx = null;
                    } else {
                        ctx.onAction({
                            kind: "CLAIM",
                            frontier_idx: frontier.index,
                        });
                    }
                });
                wrap.classList.add("clickable");
            }

            return wrap;
        }

        _renderCard(card, opts = {}) {
            const el = _el("div", "st-card");
            if (opts.small) el.classList.add("small");
            if (opts.selected) el.classList.add("selected");
            if (opts.clickable) el.classList.add("clickable");
            el.style.background = CLAN_COLORS[card.color] || "#555";
            el.dataset.color = card.color;
            el.dataset.value = String(card.value);
            el.textContent = card.value;
            return el;
        }
    }

    function _el(tag, className) {
        const el = document.createElement(tag);
        if (className) el.className = className;
        return el;
    }

    globalThis.GAME_RENDERERS = globalThis.GAME_RENDERERS || {};
    globalThis.GAME_RENDERERS.schotten_totten = SchottenTottenRenderer;
    globalThis.SchottenTottenRenderer = SchottenTottenRenderer;
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { SchottenTottenRenderer };
    }
})(typeof globalThis !== "undefined" ? globalThis : this);
