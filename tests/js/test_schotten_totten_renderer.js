/*
 * Tests for the Schotten Totten JS renderer.
 *
 * Uses jsdom to simulate a browser DOM and a fake render_data payload
 * matching what the Python SchottenTottenView adapter emits.
 */

"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { setupRenderer, collectCalls, dispatchClick } = require("./helpers/dom");

function makeRenderData(overrides = {}) {
    return {
        type: "schotten_totten",
        turn: 0,
        current_player: 0,
        viewer_pid: 0,
        opponent_pid: 1,
        deck_size: 42,
        hand_size: 6,
        frontiers: Array.from({ length: 9 }, (_, i) => ({
            index: i,
            claimed_by: null,
            sides: {
                viewer: [],
                opponent: [],
            },
            full: { viewer: false, opponent: false },
        })),
        hand: [
            { value: 1, color: "red" },
            { value: 5, color: "blue" },
            { value: 9, color: "green" },
        ],
        opponent_hand_size: 6,
        draw_pending: false,
        winner: null,
        claimed_counts: { 0: 0, 1: 0 },
        ...overrides,
    };
}

function makeCtx(overrides = {}) {
    const { calls, fn } = collectCalls();
    return {
        calls,
        ctx: {
            onAction: fn,
            isHumanTurn: true,
            legalActions: [],
            actionSchema: { type: "card_to_frontier" },
            viewerPid: 0,
            currentPlayer: 0,
            ...overrides,
        },
    };
}

test("SchottenTottenRenderer builds DOM structure with nine frontiers", () => {
    const { instance, root } = setupRenderer(
        "renderers/schotten_totten.js", "SchottenTottenRenderer"
    );
    const data = makeRenderData();
    const { ctx } = makeCtx();
    instance.render(data, ctx);

    assert.equal(root.querySelectorAll(".st-frontier").length, 9);
    assert.equal(root.querySelectorAll(".st-hand .st-card").length, 3);
});

test("SchottenTottenRenderer: click on hand card selects it", () => {
    const { instance, root } = setupRenderer(
        "renderers/schotten_totten.js", "SchottenTottenRenderer"
    );
    const data = makeRenderData();
    const { ctx } = makeCtx();
    instance.render(data, ctx);

    const cards = root.querySelectorAll(".st-hand .st-card");
    dispatchClick(cards[1]);
    assert.equal(instance.selectedCardIdx, 1);

    dispatchClick(cards[1]);
    assert.equal(instance.selectedCardIdx, null);
});

test("SchottenTottenRenderer: clicking frontier with selected card emits PLAY", () => {
    const { instance, root } = setupRenderer(
        "renderers/schotten_totten.js", "SchottenTottenRenderer"
    );
    const data = makeRenderData();
    const { calls, ctx } = makeCtx();
    instance.render(data, ctx);

    const cards = root.querySelectorAll(".st-hand .st-card");
    dispatchClick(cards[0]);
    const frontiers = root.querySelectorAll(".st-frontier");
    dispatchClick(frontiers[3]);

    assert.equal(calls.length, 1);
    assert.deepEqual(calls[0][0], {
        kind: "PLAY", card_idx: 0, frontier_idx: 3,
    });
    assert.equal(instance.selectedCardIdx, null);
});

test("SchottenTottenRenderer: clicking frontier without selected card emits CLAIM", () => {
    const { instance, root } = setupRenderer(
        "renderers/schotten_totten.js", "SchottenTottenRenderer"
    );
    const data = makeRenderData();
    const { calls, ctx } = makeCtx();
    instance.render(data, ctx);

    const frontiers = root.querySelectorAll(".st-frontier");
    dispatchClick(frontiers[7]);

    assert.equal(calls.length, 1);
    assert.deepEqual(calls[0][0], { kind: "CLAIM", frontier_idx: 7 });
});

test("SchottenTottenRenderer: non-human turn disables click handlers", () => {
    const { instance, root } = setupRenderer(
        "renderers/schotten_totten.js", "SchottenTottenRenderer"
    );
    const data = makeRenderData();
    const { calls, ctx } = makeCtx({ isHumanTurn: false });
    instance.render(data, ctx);

    const cards = root.querySelectorAll(".st-hand .st-card");
    dispatchClick(cards[0]);
    const frontiers = root.querySelectorAll(".st-frontier");
    dispatchClick(frontiers[0]);
    assert.equal(calls.length, 0);
});

test("SchottenTottenRenderer: claimed frontier gets class", () => {
    const { instance, root } = setupRenderer(
        "renderers/schotten_totten.js", "SchottenTottenRenderer"
    );
    const data = makeRenderData();
    data.frontiers[2].claimed_by = 1;
    const { ctx } = makeCtx();
    instance.render(data, ctx);
    const frontiers = root.querySelectorAll(".st-frontier");
    assert.ok(frontiers[2].classList.contains("claimed-by-1"));
});
