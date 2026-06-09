/*
 * Minimal typed WebSocket client.
 *
 * Exposes a ``GameWSClient`` that wraps browser ``WebSocket`` with:
 *
 *   * Automatic JSON encoding / decoding.
 *   * Type-indexed event listeners (``client.on("state_update", cb)``).
 *   * A ``ready()`` promise that resolves on the first server message.
 *   * Auto-reconnect with exponential backoff.
 *
 * The module is designed to be testable with no DOM — it only relies
 * on a ``WebSocket`` constructor (provided by the browser or by test
 * harnesses via ``window.WebSocket``).
 */

(function (globalThis) {
    "use strict";

    class GameWSClient {
        constructor(url) {
            this.url = url;
            this._listeners = new Map();
            this._socket = null;
            this._reconnectAttempts = 0;
            this._ready = null;
            this._readyResolve = null;
            this._shouldReconnect = true;
        }

        on(type, listener) {
            if (!this._listeners.has(type)) {
                this._listeners.set(type, new Set());
            }
            this._listeners.get(type).add(listener);
            return () => this._listeners.get(type).delete(listener);
        }

        emit(type, payload) {
            const handlers = this._listeners.get(type);
            if (handlers) {
                for (const h of handlers) {
                    try {
                        h(payload);
                    } catch (err) {
                        console.error("WS handler error", type, err);
                    }
                }
            }
            // Also emit a wildcard event so debug tooling can hook in.
            const star = this._listeners.get("*");
            if (star) {
                for (const h of star) h(type, payload);
            }
        }

        connect(WebSocketImpl) {
            const WS = WebSocketImpl || globalThis.WebSocket;
            if (!WS) {
                throw new Error("No WebSocket implementation available.");
            }
            this._ready = new Promise((resolve) => {
                this._readyResolve = resolve;
            });
            this._socket = new WS(this.url);

            this._socket.addEventListener("open", () => {
                this._reconnectAttempts = 0;
                this.emit("__open__", {});
            });
            this._socket.addEventListener("close", () => {
                this.emit("__close__", {});
                if (this._shouldReconnect) this._scheduleReconnect(WS);
            });
            this._socket.addEventListener("error", (err) => {
                this.emit("__error__", err);
            });
            this._socket.addEventListener("message", (ev) => {
                let data;
                try {
                    data = JSON.parse(ev.data);
                } catch (exc) {
                    this.emit("__error__", { message: "Invalid JSON", raw: ev.data });
                    return;
                }
                if (this._readyResolve) {
                    const r = this._readyResolve;
                    this._readyResolve = null;
                    r();
                }
                if (data && typeof data === "object" && "type" in data) {
                    this.emit(data.type, data);
                }
            });
            return this._ready;
        }

        _scheduleReconnect(WS) {
            this._reconnectAttempts++;
            const delay = Math.min(10000, 500 * 2 ** this._reconnectAttempts);
            setTimeout(() => {
                if (this._shouldReconnect) this.connect(WS);
            }, delay);
        }

        send(message) {
            if (!this._socket || this._socket.readyState !== 1) {
                throw new Error("WebSocket not open.");
            }
            this._socket.send(JSON.stringify(message));
        }

        close() {
            this._shouldReconnect = false;
            if (this._socket) this._socket.close();
        }

        ready() {
            return this._ready;
        }
    }

    // Expose module via both browser globals and CommonJS for Node-based tests.
    globalThis.GameWSClient = GameWSClient;
    if (typeof module !== "undefined" && module.exports) {
        module.exports = { GameWSClient };
    }
})(typeof globalThis !== "undefined" ? globalThis : this);
