/*
 * Action bar component.
 *
 * Shows a hint label plus per-action buttons when the renderer does
 * not handle action selection on its own (e.g. ``PASS`` in Odin).
 * Renderers always have priority; the action bar is a universal
 * fallback so the shell can always expose all legal moves to the user.
 */

(function (globalThis) {
    "use strict";

    class ActionBar {
        constructor(root, {onAction}) {
            this.root = root;
            this.onAction = onAction;
            this._message = "";
        }

        clear() {
            this.root.innerHTML = "";
            this._message = "";
        }

        setMessage(text) {
            this._message = text || "";
            this.render([]);
        }

        render(legalActions, message) {
            this.root.innerHTML = "";
            const hint = document.createElement("span");
            hint.className = "hint";
            hint.textContent = message !== undefined ? message : this._message;
            this.root.appendChild(hint);

            if (!Array.isArray(legalActions) || legalActions.length === 0) return;

            for (const act of legalActions) {
                const btn = document.createElement("button");
                btn.textContent = act.label || JSON.stringify(act.raw);
                btn.dataset.kind = (act.raw && act.raw.kind) || "RAW";
                btn.addEventListener("click", () => this.onAction(act.raw));
                this.root.appendChild(btn);
            }
        }

        renderFallbackButtons(buttons) {
            // Extra explicit buttons (e.g. "Pass", "Discard") that renderers
            // often surface outside the main canvas.
            for (const b of buttons) {
                const btn = document.createElement("button");
                btn.textContent = b.label;
                if (b.primary) btn.classList.add("primary");
                if (b.disabled) btn.disabled = true;
                btn.addEventListener("click", b.onClick);
                this.root.appendChild(btn);
            }
        }
    }

    globalThis.ActionBar = ActionBar;
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { ActionBar };
    }
})(typeof globalThis !== "undefined" ? globalThis : this);
