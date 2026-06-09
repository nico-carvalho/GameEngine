/*
 * Minimal DOM setup for renderer tests.
 *
 * Spins up a jsdom instance and registers the renderer scripts as if
 * they had been loaded via <script> tags. Returns a ``ctx`` object with
 * the window, document, root element, and the renderer class.
 */

"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { JSDOM } = require("jsdom");

const STATIC_ROOT = path.resolve(__dirname, "..", "..", "..", "interface", "static");

function bootstrapDom() {
    const dom = new JSDOM(`<!DOCTYPE html><html><body><div id="root"></div></body></html>`, {
        url: "http://localhost/",
        pretendToBeVisual: true,
    });
    const { window } = dom;
    const globalsToCopy = [
        "window", "document", "HTMLElement", "Element", "Node",
        "Event", "MouseEvent", "CustomEvent", "getComputedStyle",
    ];
    for (const k of globalsToCopy) {
        if (window[k] !== undefined && globalThis[k] === undefined) {
            globalThis[k] = window[k];
        }
    }
    globalThis.window = window;
    globalThis.document = window.document;
    return { dom, window, document: window.document };
}

function loadScript(relativePath) {
    const full = path.join(STATIC_ROOT, relativePath);
    const src = fs.readFileSync(full, "utf8");
    // Strip CommonJS-style exports to re-evaluate the IIFE in this context.
    const moduleWrapper = { exports: {} };
    const fn = new Function("module", "exports", "globalThis", src);
    fn(moduleWrapper, moduleWrapper.exports, globalThis);
    return moduleWrapper.exports;
}

function setupRenderer(rendererFile, rendererClassName) {
    const ctx = bootstrapDom();
    loadScript("components/ws_client.js");
    loadScript("components/action_bar.js");
    loadScript(rendererFile);
    const cls = globalThis[rendererClassName];
    if (!cls) {
        throw new Error(`Renderer class ${rendererClassName} not registered`);
    }
    const root = ctx.document.getElementById("root");
    const instance = new cls(root);
    return { ...ctx, root, instance, RendererClass: cls };
}

function collectCalls() {
    const calls = [];
    return { calls, fn: (...args) => calls.push(args) };
}

function dispatchClick(el) {
    const ev = new globalThis.window.MouseEvent("click", { bubbles: true, cancelable: true });
    el.dispatchEvent(ev);
}

module.exports = {
    bootstrapDom,
    loadScript,
    setupRenderer,
    collectCalls,
    dispatchClick,
};
