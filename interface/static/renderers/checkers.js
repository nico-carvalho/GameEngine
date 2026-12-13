(function () {
    "use strict";

    class CheckersRenderer {
        constructor(root) {
            this.root = root;
            this.selected = null;
        }

        render(data, ctx) {
            this.root.innerHTML = "";
            const actions = (ctx.legalActions || []).map(entry => entry.raw);
            if (!ctx.isHumanTurn) this.selected = null;
            const selectable = new Set(actions.map(a => a.path[0].join(",")));
            const board = document.createElement("div");
            board.className = "checkers-board";
            for (let row = 0; row < 10; row++) {
                for (let col = 0; col < 10; col++) {
                    const cell = document.createElement("button");
                    cell.type = "button";
                    cell.className = `checkers-square ${(row + col) % 2 ? "dark" : "light"}`;
                    cell.dataset.row = String(row); cell.dataset.col = String(col);
                    const key = `${row},${col}`;
                    const origins = actions.filter(a => a.path[0][0] === row && a.path[0][1] === col);
                    const destinations = this.selected ? actions.filter(a => a.path[0].join(",") === this.selected && a.path[a.path.length - 1][0] === row && a.path[a.path.length - 1][1] === col) : [];
                    if (ctx.isHumanTurn && selectable.has(key)) cell.classList.add("selectable");
                    if (key === this.selected) cell.classList.add("selected");
                    if (destinations.length) cell.classList.add("destination");
                    if (ctx.isHumanTurn && (origins.length || destinations.length)) {
                        cell.addEventListener("click", () => {
                            if (destinations.length === 1) {
                                const action = destinations[0]; this.selected = null;
                                ctx.onAction({kind: "MOVE", path: action.path, captures: action.captures});
                            } else if (destinations.length) {
                                help.replaceChildren();
                                for (const action of destinations) {
                                    const option = document.createElement("button");
                                    option.type = "button";
                                    option.className = "checkers-route";
                                    option.textContent = action.path.map(([r,c]) => String.fromCharCode(65+c)+(10-r)).join(" → ");
                                    option.onclick = () => {
                                        this.selected = null;
                                        ctx.onAction(action);
                                    };
                                    help.appendChild(option);
                                }
                            } else if (origins.length) {
                                this.selected = key; this.render(data, ctx);
                            }
                        });
                    } else cell.disabled = true;
                    const piece = data.board[row][col];
                    if (piece) {
                        const disc = document.createElement("span");
                        disc.className = `checkers-piece player-${piece === 1 || piece === 3 ? 0 : 1}`;
                        if (piece >= 3) { disc.classList.add("king"); disc.textContent = "♛"; }
                        cell.appendChild(disc);
                    }
                    board.appendChild(cell);
                }
            }
            this.root.appendChild(board);
            const help = document.createElement("p"); help.className = "checkers-help";
            help.textContent = "Sélectionnez une pièce surlignée, puis sa destination. Les prises maximales sont obligatoires.";
            this.root.appendChild(help);
        }
    }
    globalThis.GAME_RENDERERS = globalThis.GAME_RENDERERS || {};
    globalThis.GAME_RENDERERS.checkers = CheckersRenderer;
    globalThis.CheckersRenderer = CheckersRenderer;
    if (typeof module !== "undefined" && module.exports) module.exports = { CheckersRenderer };
})();
