/*
 * Kingdomino renderer.
 *
 * Shows every player's 5x5 board (current viewer highlighted), the
 * draft row on the right, and a placement bar for the current tile.
 *
 * Interaction:
 *   - DRAFT phase: click any available draft slot to ``SELECT``.
 *   - PLACEMENT phase: pick a rotation (0/90/180/270) then click a
 *     highlighted cell on the active player's board to ``PLACE``.
 *     Clicking the "Discard" button sends ``DISCARD`` when no legal
 *     placement exists.
 */

(function (globalThis) {
    "use strict";

    const TERRAIN_COLORS = {
        wheat: "#d9c35c",
        forest: "#2e7d45",
        water: "#3a7bbf",
        grass: "#8bc34a",
        swamp: "#8b5a2b",
        mine: "#4a4a4a",
        castle: "#bfbfbf",
    };

    class KingdominoRenderer {
        constructor(root) {
            this.root = root;
            this.rotation = 0;
            this._data = null;
            this._ctx = null;
            this._build();
        }

        _build() {
            this.root.innerHTML = "";
            this.root.classList.add("kd-renderer");
            this.boardsEl = _el("div", "kd-boards");
            this.sideEl = _el("div", "kd-side");
            this.placementBarEl = _el("div", "kd-placement-bar");
            this.driverEl = _el("div", "kd-driver");

            this.root.appendChild(this.boardsEl);
            this.root.appendChild(this.sideEl);
            this.root.appendChild(this.placementBarEl);
            this.root.appendChild(this.driverEl);
        }

        render(data, ctx) {
            this._data = data;
            this._ctx = ctx;

            this._renderBoards(data, ctx);
            this._renderDraft(data, ctx);
            this._renderPlacement(data, ctx);
            this._renderDriver(data, ctx);
        }

        _renderBoards(data, ctx) {
            this.boardsEl.innerHTML = "";
            const validSet = new Set(
                (data.valid_placements || []).map((p) =>
                    `${p.x},${p.y},${p.rotation}`
                )
            );
            const activePid = data.current_tile ? data.current_tile.player_id : null;
            const pids = Object.keys(data.boards).map(Number).sort((a, b) => a - b);
            for (const pid of pids) {
                const board = data.boards[pid];
                const wrap = _el("div", "kd-board");
                if (pid === data.viewer_pid) wrap.classList.add("viewer");
                if (pid === data.current_player) wrap.classList.add("current");

                const title = _el("div", "kd-board-title");
                title.textContent = `P${pid} ${board.name || ""} — ${board.score} pts`;
                wrap.appendChild(title);

                const grid = _el("div", "kd-grid");
                const size = board.bounds.size;
                const placements = pid === activePid ? data.valid_placements || [] : [];
                const mx = Math.min(board.bounds.min_x, ...placements.map(p => p.x));
                const my = Math.min(board.bounds.min_y, ...placements.map(p => p.y));
                const endX = Math.max(mx + size, board.bounds.max_x + 1, ...placements.map(p => p.x + 1));
                const endY = Math.max(my + size, board.bounds.max_y + 1, ...placements.map(p => p.y + 1));
                grid.style.gridTemplateColumns = `repeat(${endX - mx}, 1fr)`;

                for (let y = my; y < endY; y++) {
                    for (let x = mx; x < endX; x++) {
                        const cell = _el("div", "kd-cell");
                        cell.dataset.x = String(x);
                        cell.dataset.y = String(y);
                        const placed = board.grid[`${x},${y}`];
                        if (placed) {
                            cell.style.background =
                                TERRAIN_COLORS[placed.terrain] || "#444";
                            cell.classList.add("placed");
                            if (placed.terrain === "castle") {
                                cell.classList.add("castle");
                                cell.textContent = "♛";
                            } else {
                                cell.textContent = "●".repeat(placed.crowns);
                            }
                        }
                        if (
                            ctx.isHumanTurn &&
                            pid === activePid &&
                            data.phase === "placement"
                        ) {
                            const key = `${x},${y},${this.rotation}`;
                            if (validSet.has(key)) {
                                cell.classList.add("valid-target");
                                cell.addEventListener("click", () => {
                                    ctx.onAction({
                                        kind: "PLACE",
                                        x,
                                        y,
                                        rotation: this.rotation,
                                    });
                                });
                            }
                        }
                        grid.appendChild(cell);
                    }
                }

                wrap.appendChild(grid);
                this.boardsEl.appendChild(wrap);
            }
        }

        _renderDraft(data, ctx) {
            this.sideEl.innerHTML = "";
            const header = _el("div", "kd-side-header");
            header.textContent = `Draft (phase: ${data.phase}) · Pick order: ${(data.pick_order || []).map(p => "P" + p).join(" → ")}`;
            this.sideEl.appendChild(header);

            const draft = _el("div", "kd-draft");
            for (const slot of data.draft || []) {
                const tile = slot.tile;
                const el = _el("div", "kd-draft-slot");
                if (slot.selected_by !== null && slot.selected_by !== undefined) {
                    el.classList.add("taken");
                    el.dataset.takenBy = String(slot.selected_by);
                }
                el.appendChild(this._renderTile(tile));
                const idx = _el("div", "kd-slot-idx");
                idx.textContent =
                    slot.selected_by == null
                        ? `#${slot.index}`
                        : `#${slot.index} → P${slot.selected_by}`;
                el.appendChild(idx);

                if (
                    ctx.isHumanTurn &&
                    data.phase === "draft" &&
                    slot.selected_by == null
                ) {
                    el.classList.add("clickable");
                    el.addEventListener("click", () => {
                        ctx.onAction({kind: "SELECT", slot_idx: slot.index});
                    });
                }
                draft.appendChild(el);
            }
            this.sideEl.appendChild(draft);
        }

        _renderPlacement(data, ctx) {
            this.placementBarEl.innerHTML = "";
            if (!data.current_tile) {
                const tip = _el("span", "kd-hint");
                tip.textContent = "No tile to place.";
                this.placementBarEl.appendChild(tip);
                return;
            }
            const label = _el("span", "kd-hint");
            label.textContent = `Place tile for P${data.current_tile.player_id}:`;
            this.placementBarEl.appendChild(label);

            const tileBox = _el("div", "kd-tile-preview");
            tileBox.style.transform = `rotate(${this.rotation * 90}deg)`;
            tileBox.appendChild(this._renderTile(data.current_tile.tile));
            this.placementBarEl.appendChild(tileBox);

            if (ctx.isHumanTurn && data.phase === "placement") {
                const rotBtn = _el("button", "kd-rotate");
                rotBtn.textContent = `Rotate (${this.rotation * 90}°)`;
                rotBtn.addEventListener("click", () => {
                    this.rotation = (this.rotation + 1) % 4;
                    this.render(this._data, this._ctx);
                });
                this.placementBarEl.appendChild(rotBtn);

                const hasLegalPlacement =
                    (data.valid_placements || []).length > 0;
                if (!hasLegalPlacement) {
                    const disc = _el("button", "kd-discard primary");
                    disc.textContent = "Discard";
                    disc.addEventListener("click", () =>
                        ctx.onAction({kind: "DISCARD"})
                    );
                    this.placementBarEl.appendChild(disc);
                }
            }
        }

        _renderDriver(data, ctx) {
            this.driverEl.innerHTML = "";
            const queueStr = (data.placement_queue || [])
                .map((e, i) =>
                    i === data.placement_idx
                        ? `*P${e.player_id}*`
                        : `P${e.player_id}`
                )
                .join(" → ");
            this.driverEl.textContent =
                `Stack: ${data.tile_stack_size} · Queue: ${queueStr || "(empty)"} · ` +
                `Scores: ` +
                Object.entries(data.scores || {})
                    .map(([p, s]) => `P${p}=${s}`)
                    .join(" ");
        }

        _renderTile(tile) {
            const el = _el("div", "kd-tile");
            const left = _el("div", "kd-half");
            left.style.background = TERRAIN_COLORS[tile.left.terrain] || "#444";
            left.textContent = "●".repeat(tile.left.crowns);
            const right = _el("div", "kd-half");
            right.style.background = TERRAIN_COLORS[tile.right.terrain] || "#444";
            right.textContent = "●".repeat(tile.right.crowns);
            const id = _el("div", "kd-tile-id");
            id.textContent = `#${tile.tile_id}`;
            el.appendChild(left);
            el.appendChild(right);
            el.appendChild(id);
            return el;
        }
    }

    function _el(tag, className) {
        const el = document.createElement(tag);
        if (className) el.className = className;
        return el;
    }

    globalThis.GAME_RENDERERS = globalThis.GAME_RENDERERS || {};
    globalThis.GAME_RENDERERS.kingdomino = KingdominoRenderer;
    globalThis.KingdominoRenderer = KingdominoRenderer;
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { KingdominoRenderer };
    }
})(typeof globalThis !== "undefined" ? globalThis : this);
