/*
 * Tests for the Kingdomino JS renderer.
 */

"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { setupRenderer, collectCalls, dispatchClick } = require("./helpers/dom");

function makeTile(tid, l = "wheat", r = "forest") {
    return {
        tile_id: tid,
        left: { terrain: l, crowns: 0 },
        right: { terrain: r, crowns: 1 },
    };
}

function makeBoard(pid, overrides = {}) {
    return {
        player_id: pid,
        name: `King${pid}`,
        grid: { "0,0": { tile_id: 0, terrain: "castle", crowns: 0 } },
        bounds: { min_x: -2, max_x: 2, min_y: -2, max_y: 2, size: 5 },
        discarded: [],
        score: 0,
        score_breakdown: { domains: [], empire_du_milieu: 0, harmonie: 0 },
        ...overrides,
    };
}

function makeDraftData(phase = "draft") {
    return {
        type: "kingdomino",
        turn: 1,
        phase,
        current_player: 0,
        viewer_pid: 0,
        num_players: 2,
        draft_size: 4,
        tile_stack_size: 20,
        boards: { 0: makeBoard(0), 1: makeBoard(1) },
        draft: [
            { index: 0, tile: makeTile(1), selected_by: null },
            { index: 1, tile: makeTile(2), selected_by: null },
            { index: 2, tile: makeTile(3), selected_by: 1 },
            { index: 3, tile: makeTile(4), selected_by: null },
        ],
        placement_queue: [],
        placement_idx: 0,
        current_tile: null,
        valid_placements: [],
        scores: { 0: 0, 1: 0 },
        winner: null,
        is_game_over: false,
    };
}

function makePlacementData() {
    return {
        ...makeDraftData("placement"),
        placement_queue: [{ player_id: 0, tile: makeTile(5) }],
        placement_idx: 0,
        current_tile: { player_id: 0, tile: makeTile(5) },
        valid_placements: [
            { x: 1, y: 0, rotation: 0 },
            { x: -1, y: 0, rotation: 0 },
            { x: 0, y: 1, rotation: 1 },
        ],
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
            actionSchema: { type: "select_draft_slot" },
            viewerPid: 0,
            currentPlayer: 0,
            ...overrides,
        },
    };
}

test("KingdominoRenderer renders boards + draft slots", () => {
    const { instance, root } = setupRenderer(
        "renderers/kingdomino.js", "KingdominoRenderer"
    );
    instance.render(makeDraftData(), makeCtx().ctx);
    assert.equal(root.querySelectorAll(".kd-board").length, 2);
    assert.equal(root.querySelectorAll(".kd-draft-slot").length, 4);
    assert.equal(root.querySelectorAll(".kd-draft-slot.taken").length, 1);
});

test("KingdominoRenderer: clicking a free draft slot emits SELECT", () => {
    const { instance, root } = setupRenderer(
        "renderers/kingdomino.js", "KingdominoRenderer"
    );
    const { calls, ctx } = makeCtx();
    instance.render(makeDraftData(), ctx);
    const slots = root.querySelectorAll(".kd-draft-slot.clickable");
    dispatchClick(slots[0]);
    assert.equal(calls.length, 1);
    assert.deepEqual(calls[0][0], { kind: "SELECT", slot_idx: 0 });
});

test("KingdominoRenderer: taken slot is not clickable", () => {
    const { instance, root } = setupRenderer(
        "renderers/kingdomino.js", "KingdominoRenderer"
    );
    const { calls, ctx } = makeCtx();
    instance.render(makeDraftData(), ctx);
    const taken = root.querySelector(".kd-draft-slot.taken");
    dispatchClick(taken);
    assert.equal(calls.length, 0);
});

test("KingdominoRenderer: placement phase highlights valid cells and clicks emit PLACE", () => {
    const { instance, root } = setupRenderer(
        "renderers/kingdomino.js", "KingdominoRenderer"
    );
    const { calls, ctx } = makeCtx();
    instance.render(makePlacementData(), ctx);
    // rotation starts at 0 → two valid placements.
    const valid = root.querySelectorAll(".kd-cell.valid-target");
    assert.equal(valid.length, 2);
    dispatchClick(valid[0]);
    assert.equal(calls.length, 1);
    assert.equal(calls[0][0].kind, "PLACE");
    assert.equal(calls[0][0].rotation, 0);
});

test("KingdominoRenderer: rotation button re-renders with new rotation", () => {
    const { instance, root } = setupRenderer(
        "renderers/kingdomino.js", "KingdominoRenderer"
    );
    instance.render(makePlacementData(), makeCtx().ctx);
    let rotBtn = root.querySelector(".kd-rotate");
    dispatchClick(rotBtn);
    assert.equal(instance.rotation, 1);
    // rotation=1 has one valid placement in our fake data
    const valid = root.querySelectorAll(".kd-cell.valid-target");
    assert.equal(valid.length, 1);
});

test("KingdominoRenderer: discard button appears when no valid placements", () => {
    const { instance, root } = setupRenderer(
        "renderers/kingdomino.js", "KingdominoRenderer"
    );
    const data = makePlacementData();
    data.valid_placements = [];
    const { calls, ctx } = makeCtx();
    instance.render(data, ctx);
    const discard = root.querySelector(".kd-discard");
    assert.ok(discard, "discard button should exist");
    dispatchClick(discard);
    assert.deepEqual(calls[0][0], { kind: "DISCARD" });
});


test("Mighty Duel shows negative placement origins on the initial castle board", () => {
    const { instance, root } = setupRenderer("renderers/kingdomino.js", "KingdominoRenderer");
    const data = makePlacementData();
    data.boards[0].bounds = {min_x: 0, max_x: 0, min_y: 0, max_y: 0, size: 7};
    instance.render(data, makeCtx().ctx);
    assert.equal(root.querySelectorAll(".kd-cell.valid-target").length, 2);
});
