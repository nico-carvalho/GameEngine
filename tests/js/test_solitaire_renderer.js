/*
 * Tests for the Solitaire JS renderer.
 */

"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { setupRenderer, collectCalls, dispatchClick } = require("./helpers/dom");

function card(id, rank, suit, color, label) {
    return {
        id,
        rank,
        suit,
        color,
        label,
        rank_label: label.slice(0, -1),
        suit_label: label.slice(-1),
    };
}

function makeData(overrides = {}) {
    return {
        type: "solitaire",
        turn: 0,
        current_player: 0,
        viewer_pid: 0,
        stock_size: 24,
        waste: [card(26, 1, "hearts", "red", "AH")],
        waste_top: card(26, 1, "hearts", "red", "AH"),
        foundations: {
            clubs: { suit: "clubs", count: 0, top: null },
            diamonds: { suit: "diamonds", count: 0, top: null },
            hearts: { suit: "hearts", count: 0, top: null },
            spades: { suit: "spades", count: 0, top: null },
        },
        tableau: [
            [{ face_up: true, card: card(6, 7, "clubs", "black", "7C"), row: 0, col: 0 }],
            [],
            [],
            [],
            [],
            [],
            [],
        ],
        foundation_count: 0,
        face_down_count: 21,
        is_game_over: false,
        is_won: false,
        ...overrides,
    };
}

function makeCtx(legalActions, overrides = {}) {
    const { calls, fn } = collectCalls();
    return {
        calls,
        ctx: {
            onAction: fn,
            isHumanTurn: true,
            legalActions,
            actionSchema: { type: "solitaire_move" },
            viewerPid: 0,
            currentPlayer: 0,
            ...overrides,
        },
    };
}

test("SolitaireRenderer renders stock, foundations, and seven columns", () => {
    const { instance, root } = setupRenderer(
        "renderers/solitaire.js",
        "SolitaireRenderer"
    );
    instance.render(makeData(), makeCtx([]).ctx);

    assert.equal(root.querySelectorAll(".sol-stock").length, 1);
    assert.equal(root.querySelectorAll(".sol-foundation").length, 4);
    assert.equal(root.querySelectorAll(".sol-column").length, 7);
});

test("SolitaireRenderer emits DRAW_STOCK when stock click is legal", () => {
    const { instance, root } = setupRenderer(
        "renderers/solitaire.js",
        "SolitaireRenderer"
    );
    const { calls, ctx } = makeCtx([
        { raw: { kind: "DRAW_STOCK" }, label: "Draw 3" },
    ]);
    instance.render(makeData(), ctx);

    dispatchClick(root.querySelector(".sol-stock"));

    assert.equal(calls.length, 1);
    assert.deepEqual(calls[0][0], { kind: "DRAW_STOCK" });
});

test("SolitaireRenderer emits RESET_STOCK when stock is empty", () => {
    const { instance, root } = setupRenderer(
        "renderers/solitaire.js",
        "SolitaireRenderer"
    );
    const { calls, ctx } = makeCtx([
        { raw: { kind: "RESET_STOCK" }, label: "Recycle waste" },
    ]);
    instance.render(makeData({ stock_size: 0 }), ctx);

    const stock = root.querySelector(".sol-stock");
    assert.equal(stock.textContent, "Reset");
    dispatchClick(stock);

    assert.equal(calls.length, 1);
    assert.deepEqual(calls[0][0], { kind: "RESET_STOCK" });
});

test("SolitaireRenderer moves selected waste card to a legal tableau target", () => {
    const { instance, root } = setupRenderer(
        "renderers/solitaire.js",
        "SolitaireRenderer"
    );
    const { calls, ctx } = makeCtx([
        {
            raw: { kind: "WASTE_TO_TABLEAU", target_col: 0 },
            label: "Waste to column 1",
        },
    ]);
    instance.render(makeData(), ctx);

    dispatchClick(root.querySelector('[data-card-id="26"]'));
    assert.equal(instance.selection.type, "waste");
    dispatchClick(root.querySelector('.sol-column[data-col="0"]'));

    assert.equal(calls.length, 1);
    assert.deepEqual(calls[0][0], { kind: "WASTE_TO_TABLEAU", target_col: 0 });
});

test("SolitaireRenderer accepts clicking the visible top card of a target column", () => {
    const { instance, root } = setupRenderer(
        "renderers/solitaire.js",
        "SolitaireRenderer"
    );
    const data = makeData({
        waste: [card(9, 10, "clubs", "black", "10C")],
        waste_top: card(9, 10, "clubs", "black", "10C"),
        tableau: [
            [{ face_up: true, card: card(36, 11, "hearts", "red", "JH"), row: 0, col: 0 }],
            [],
            [],
            [],
            [],
            [],
            [],
        ],
    });
    const { calls, ctx } = makeCtx([
        {
            raw: { kind: "WASTE_TO_TABLEAU", target_col: 0 },
            label: "Waste to column 1",
        },
    ]);
    instance.render(data, ctx);

    dispatchClick(root.querySelector('[data-card-id="9"]'));
    dispatchClick(root.querySelector('[data-card-id="36"]'));

    assert.equal(calls.length, 1);
    assert.deepEqual(calls[0][0], { kind: "WASTE_TO_TABLEAU", target_col: 0 });
});

test("SolitaireRenderer moves selected tableau top card to foundation", () => {
    const { instance, root } = setupRenderer(
        "renderers/solitaire.js",
        "SolitaireRenderer"
    );
    const data = makeData({
        waste: [],
        waste_top: null,
        tableau: [
            [{ face_up: true, card: card(0, 1, "clubs", "black", "AC"), row: 0, col: 0 }],
            [],
            [],
            [],
            [],
            [],
            [],
        ],
    });
    const { calls, ctx } = makeCtx([
        {
            raw: { kind: "TABLEAU_TO_FOUNDATION", source_col: 0 },
            label: "Column 1 to foundation",
        },
    ]);
    instance.render(data, ctx);

    dispatchClick(root.querySelector('[data-card-id="0"]'));
    dispatchClick(root.querySelector('.sol-foundation[data-suit="clubs"]'));

    assert.equal(calls.length, 1);
    assert.deepEqual(calls[0][0], {
        kind: "TABLEAU_TO_FOUNDATION",
        source_col: 0,
    });
});

test("SolitaireRenderer does not send selected card to wrong foundation pile", () => {
    const { instance, root } = setupRenderer(
        "renderers/solitaire.js",
        "SolitaireRenderer"
    );
    const data = makeData({
        waste: [card(26, 1, "hearts", "red", "AH")],
        waste_top: card(26, 1, "hearts", "red", "AH"),
    });
    const { calls, ctx } = makeCtx([
        {
            raw: { kind: "WASTE_TO_FOUNDATION" },
            label: "Waste to foundation",
        },
    ]);
    instance.render(data, ctx);

    dispatchClick(root.querySelector('[data-card-id="26"]'));
    dispatchClick(root.querySelector('.sol-foundation[data-suit="clubs"]'));

    assert.equal(calls.length, 0);
    assert.equal(instance.selection.type, "waste");
});

test("SolitaireRenderer moves selected foundation card to tableau", () => {
    const { instance, root } = setupRenderer(
        "renderers/solitaire.js",
        "SolitaireRenderer"
    );
    const data = makeData({
        waste: [],
        waste_top: null,
        foundations: {
            clubs: {
                suit: "clubs",
                count: 2,
                top: card(1, 2, "clubs", "black", "2C"),
            },
            diamonds: { suit: "diamonds", count: 0, top: null },
            hearts: { suit: "hearts", count: 0, top: null },
            spades: { suit: "spades", count: 0, top: null },
        },
        tableau: [
            [{ face_up: true, card: card(28, 3, "hearts", "red", "3H"), row: 0, col: 0 }],
            [],
            [],
            [],
            [],
            [],
            [],
        ],
        foundation_count: 2,
    });
    const { calls, ctx } = makeCtx([
        {
            raw: {
                kind: "FOUNDATION_TO_TABLEAU",
                source_suit: "clubs",
                target_col: 0,
            },
            label: "clubs foundation to column 1",
        },
    ]);
    instance.render(data, ctx);

    dispatchClick(root.querySelector('.sol-foundation[data-suit="clubs"]'));
    assert.equal(instance.selection.type, "foundation");
    dispatchClick(root.querySelector('.sol-column[data-col="0"]'));

    assert.equal(calls.length, 1);
    assert.deepEqual(calls[0][0], {
        kind: "FOUNDATION_TO_TABLEAU",
        source_suit: "clubs",
        target_col: 0,
    });
});
