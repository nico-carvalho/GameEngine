/*
 * Tests for the 4-in-a-row JS renderer.
 */

"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { setupRenderer, collectCalls, dispatchClick } = require("./helpers/dom");

function makeRenderData(overrides = {}) {
    return {
        type: "four_in_a_row",
        turn: 4,
        rows: 6,
        cols: 7,
        connect: 4,
        grid: [
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 2, 0, 0, 0],
            [1, 1, 0, 1, 2, 0, 0],
        ],
        current_player: 0,
        viewer_pid: 0,
        winner: null,
        is_draw: false,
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
            actionSchema: { type: "drop_column" },
            viewerPid: 0,
            currentPlayer: 0,
            ...overrides,
        },
    };
}

test("FourInARowRenderer renders grid, column buttons, and discs", () => {
    const { instance, root } = setupRenderer(
        "renderers/four_in_a_row.js", "FourInARowRenderer"
    );
    instance.render(makeRenderData(), makeCtx().ctx);

    assert.equal(root.querySelectorAll(".fiar-cell").length, 42);
    assert.equal(root.querySelectorAll(".fiar-col-btn").length, 7);
    assert.equal(root.querySelectorAll(".fiar-disc").length, 5);
});

test("FourInARowRenderer emits DROP for legal column click", () => {
    const { instance, root } = setupRenderer(
        "renderers/four_in_a_row.js", "FourInARowRenderer"
    );
    const legal = [
        { raw: { kind: "DROP", column: 2 }, label: "Col 2" },
        { raw: { kind: "DROP", column: 3 }, label: "Col 3" },
    ];
    const { calls, ctx } = makeCtx(legal);
    instance.render(makeRenderData(), ctx);

    const buttons = root.querySelectorAll(".fiar-col-btn");
    dispatchClick(buttons[2]);
    assert.deepEqual(calls[0][0], { kind: "DROP", column: 2 });
});

test("FourInARowRenderer emits DROP for legal grid cell click", () => {
    const { instance, root } = setupRenderer(
        "renderers/four_in_a_row.js", "FourInARowRenderer"
    );
    const legal = [{ raw: { kind: "DROP", column: 3 }, label: "Col 3" }];
    const { calls, ctx } = makeCtx(legal);
    instance.render(makeRenderData(), ctx);

    const cells = root.querySelectorAll(".fiar-cell");
    dispatchClick(cells[3]);
    assert.deepEqual(calls[0][0], { kind: "DROP", column: 3 });
});

test("FourInARowRenderer disables illegal columns", () => {
    const { instance, root } = setupRenderer(
        "renderers/four_in_a_row.js", "FourInARowRenderer"
    );
    const legal = [{ raw: { kind: "DROP", column: 4 }, label: "Col 4" }];
    instance.render(makeRenderData(), makeCtx(legal).ctx);

    const buttons = root.querySelectorAll(".fiar-col-btn");
    assert.equal(buttons[3].disabled, true);
    assert.equal(buttons[4].disabled, false);
});

test("FourInARowRenderer shows terminal winner", () => {
    const { instance, root } = setupRenderer(
        "renderers/four_in_a_row.js", "FourInARowRenderer"
    );
    instance.render(
        makeRenderData({ is_game_over: true, winner: 1 }),
        makeCtx([], { isHumanTurn: false }).ctx
    );
    assert.match(root.querySelector(".fiar-hud").textContent, /Winner: P1/);
});
