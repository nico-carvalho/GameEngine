/*
 * Replay / move history display.
 *
 * Renders the current session's history inside the sidebar. Clicking a
 * history entry does not currently rewind (that requires server
 * support for replay_step), but the ``onUndo`` callback wires the
 * "Undo" button to the GameManager.
 */

(function (globalThis) {
    "use strict";

    class ReplayBar {
        constructor(root, {onUndo}) {
            this.panel = root;
            this.list = root.querySelector("#history-list");
            this.undoBtn = root.querySelector("#undo-btn");
            this.onUndo = onUndo;
            if (this.undoBtn) {
                this.undoBtn.addEventListener("click", () => this.onUndo && this.onUndo());
            }
        }

        show() { this.panel.classList.remove("hidden"); }
        hide() { this.panel.classList.add("hidden"); }

        render(history) {
            this.list.innerHTML = "";
            if (!Array.isArray(history) || history.length === 0) {
                const li = document.createElement("li");
                li.textContent = "(no moves yet)";
                li.className = "empty";
                this.list.appendChild(li);
                return;
            }
            for (const entry of history) {
                const li = document.createElement("li");
                if (entry.is_chance) li.classList.add("chance");
                const t = document.createElement("span");
                t.className = "history-turn";
                t.textContent = entry.turn;
                li.appendChild(t);
                const who = entry.is_chance ? "Chance" : `P${entry.player_id}`;
                const span = document.createElement("span");
                span.textContent = `${who}: ${entry.label}`;
                li.appendChild(span);
                this.list.appendChild(li);
            }
            this.list.scrollTop = this.list.scrollHeight;
        }
    }

    globalThis.ReplayBar = ReplayBar;
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { ReplayBar };
    }
})(typeof globalThis !== "undefined" ? globalThis : this);
