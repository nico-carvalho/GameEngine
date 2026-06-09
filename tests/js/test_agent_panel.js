/*
 * Tests for the setup panel game/agent filtering.
 */

"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { bootstrapDom, loadScript, collectCalls, dispatchClick } = require("./helpers/dom");

function setupPanel() {
    const ctx = bootstrapDom();
    ctx.document.body.innerHTML = `
        <select id="game-select"></select>
        <div id="seats"></div>
        <input id="seed-input" />
        <button id="start-btn">Start</button>
    `;
    loadScript("components/agent_panel.js");
    const { calls, fn } = collectCalls();
    const panel = new globalThis.AgentPanel(ctx.document.body, { onStart: fn });
    return { ...ctx, panel, calls };
}

const games = [
    { key: "four_in_a_row", display_name: "4 in a Row", min_players: 2, max_players: 2, default_players: 2 },
    { key: "schotten_totten", display_name: "Schotten Totten", min_players: 2, max_players: 2, default_players: 2 },
];

const agents = [
    { key: "human", display_name: "Human", is_human: true, supported_games: null },
    { key: "heuristic", display_name: "Heuristic", is_human: false, supported_games: null },
    { key: "rl", display_name: "RL", is_human: false, supported_games: ["four_in_a_row"] },
];

test("AgentPanel offers RL for 4-in-a-row", () => {
    const { panel, document } = setupPanel();
    panel.setManifest({ games, agents });

    const options = Array.from(document.querySelectorAll("select[data-seat-idx] option"))
        .map((opt) => opt.value);
    assert.ok(options.includes("rl"));
});

test("AgentPanel hides RL for unsupported games", () => {
    const { panel, document } = setupPanel();
    panel.setManifest({ games, agents });
    document.querySelector("#game-select").value = "schotten_totten";
    document.querySelector("#game-select")
        .dispatchEvent(new globalThis.window.Event("change"));

    const options = Array.from(document.querySelectorAll("select[data-seat-idx] option"))
        .map((opt) => opt.value);
    assert.equal(options.includes("rl"), false);
});

test("AgentPanel can start 4-in-a-row with RL selected", () => {
    const { panel, document, calls } = setupPanel();
    panel.setManifest({ games, agents });

    const seatSelectors = document.querySelectorAll("select[data-seat-idx]");
    seatSelectors[1].value = "rl";
    dispatchClick(document.querySelector("#start-btn"));

    assert.equal(calls[0][0].game, "four_in_a_row");
    assert.deepEqual(calls[0][0].players, ["human", "rl"]);
});
