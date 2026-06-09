/*
 * Tests for the Odin JS renderer.
 */

"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { setupRenderer, collectCalls, dispatchClick } = require("./helpers/dom");

function mkCard(v, color, idx) {
    return { value: v, color, color_index: idx };
}

function makeRenderData(overrides = {}) {
    return {
        type: "odin",
        turn: 3,
        round: 1,
        phase: "play",
        current_player: 0,
        viewer_pid: 0,
        num_players: 3,
        point_limit: 15,
        scores: [0, 2, 1],
        hands: [
            {
                player_id: 0,
                hand_size: 3,
                score: 0,
                is_current: true,
                is_viewer: true,
                is_last_player: false,
                cards: [mkCard(3, "red", 0), mkCard(5, "blue", 1), mkCard(7, "green", 2)],
            },
            {
                player_id: 1,
                hand_size: 4,
                score: 2,
                is_current: false,
                is_viewer: false,
                is_last_player: true,
            },
            {
                player_id: 2,
                hand_size: 5,
                score: 1,
                is_current: false,
                is_viewer: false,
                is_last_player: false,
            },
        ],
        table: [mkCard(2, "yellow", 3)],
        table_value: 2,
        table_size: 1,
        consecutive_passes: 0,
        last_player: 1,
        pending_old_cards: [],
        discard_size: 0,
        winner: null,
        is_game_over: false,
        ...overrides,
    };
}

function makeCtx(legalActions = [], overrides = {}) {
    const { calls, fn } = collectCalls();
    return {
        calls,
        ctx: {
            onAction: fn,
            isHumanTurn: true,
            legalActions,
            actionSchema: { type: "play_or_pass" },
            viewerPid: 0,
            currentPlayer: 0,
            ...overrides,
        },
    };
}

test("OdinRenderer renders players, table, hand", () => {
    const { instance, root } = setupRenderer(
        "renderers/odin.js", "OdinRenderer"
    );
    instance.render(makeRenderData(), makeCtx().ctx);

    assert.equal(root.querySelectorAll(".odin-player").length, 3);
    assert.equal(root.querySelectorAll(".odin-table-row .odin-card").length, 1);
    assert.equal(root.querySelectorAll(".odin-hand-row .odin-card").length, 3);
});

test("OdinRenderer: clicking hand card toggles selection", () => {
    const { instance, root } = setupRenderer(
        "renderers/odin.js", "OdinRenderer"
    );
    instance.render(makeRenderData(), makeCtx().ctx);

    const cards = root.querySelectorAll(".odin-hand-row .odin-card");
    dispatchClick(cards[0]);
    assert.equal(instance.selected.size, 1);
    dispatchClick(cards[0]);
    assert.equal(instance.selected.size, 0);
});

test("OdinRenderer: PLAY button disabled without legal match", () => {
    const { instance, root } = setupRenderer(
        "renderers/odin.js", "OdinRenderer"
    );
    instance.render(makeRenderData(), makeCtx([]).ctx);

    const cards = root.querySelectorAll(".odin-hand-row .odin-card");
    dispatchClick(cards[0]);
    const playBtn = root.querySelector(".odin-btn.primary");
    assert.equal(playBtn.disabled, true);
});

test("OdinRenderer: PLAY button emits PLAY action when selection is legal", () => {
    const { instance, root } = setupRenderer(
        "renderers/odin.js", "OdinRenderer"
    );
    const legal = [
        {
            raw: {
                kind: "PLAY",
                cards: [{ value: 3, color: "red", color_index: 0 }],
            },
            label: "Play 3R",
        },
    ];
    const { calls, ctx } = makeCtx(legal);
    instance.render(makeRenderData(), ctx);
    const cards = root.querySelectorAll(".odin-hand-row .odin-card");
    dispatchClick(cards[0]);
    const playBtn = root.querySelector(".odin-btn.primary");
    assert.equal(playBtn.disabled, false);
    dispatchClick(playBtn);
    assert.equal(calls.length, 1);
    assert.equal(calls[0][0].kind, "PLAY");
    assert.equal(calls[0][0].cards.length, 1);
});

test("OdinRenderer: PASS button emits PASS when allowed", () => {
    const { instance, root } = setupRenderer(
        "renderers/odin.js", "OdinRenderer"
    );
    const legal = [{ raw: { kind: "PASS" }, label: "Pass" }];
    const { calls, ctx } = makeCtx(legal);
    instance.render(makeRenderData(), ctx);
    const buttons = root.querySelectorAll(".odin-btn");
    const passBtn = Array.from(buttons).find((b) => b.textContent === "Pass");
    dispatchClick(passBtn);
    assert.deepEqual(calls[0][0], { kind: "PASS" });
});

test("OdinRenderer: KEEP phase renders pending cards and emits KEEP", () => {
    const { instance, root } = setupRenderer(
        "renderers/odin.js", "OdinRenderer"
    );
    const data = makeRenderData({
        phase: "keep",
        pending_old_cards: [mkCard(4, "red", 0), mkCard(6, "blue", 1)],
    });
    const { calls, ctx } = makeCtx();
    instance.render(data, ctx);
    const cards = root.querySelectorAll(".odin-hand-row .odin-card");
    assert.equal(cards.length, 2);
    dispatchClick(cards[1]);
    assert.equal(calls.length, 1);
    assert.equal(calls[0][0].kind, "KEEP");
    assert.equal(calls[0][0].card.value, 6);
});

test("OdinRenderer: selection resets when turn advances", () => {
    const { instance, root } = setupRenderer(
        "renderers/odin.js", "OdinRenderer"
    );
    instance.render(makeRenderData({ turn: 3 }), makeCtx().ctx);
    const cards = root.querySelectorAll(".odin-hand-row .odin-card");
    dispatchClick(cards[0]);
    assert.equal(instance.selected.size, 1);
    instance.render(makeRenderData({ turn: 4 }), makeCtx().ctx);
    assert.equal(instance.selected.size, 0);
});
