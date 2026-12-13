"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { setupRenderer, collectCalls, dispatchClick } = require("./helpers/dom");

function data() {
    const board = Array.from({length: 10}, () => Array(10).fill(0));
    board[6][1] = 1; board[5][2] = 2; board[0][1] = 4;
    return {type: "checkers", board, current_player: 0, viewer_pid: 0, ply_count: 4};
}

function context(actions, human = true) {
    const {calls, fn} = collectCalls();
    return {calls, ctx: {isHumanTurn: human, onAction: fn, legalActions: actions.map(raw => ({raw, label: "move"}))}};
}

test("CheckersRenderer draws 100 squares and pieces", () => {
    const {instance, root} = setupRenderer("renderers/checkers.js", "CheckersRenderer");
    instance.render(data(), context([]).ctx);
    assert.equal(root.querySelectorAll(".checkers-square").length, 100);
    assert.equal(root.querySelectorAll(".checkers-piece").length, 3);
    assert.equal(root.querySelectorAll(".checkers-piece.king").length, 1);
});

test("CheckersRenderer selects origin then emits complete capture path", () => {
    const {instance, root} = setupRenderer("renderers/checkers.js", "CheckersRenderer");
    const raw = {kind: "MOVE", path: [[6,1],[4,3]], captures: [[5,2]]};
    const {calls, ctx} = context([raw]);
    instance.render(data(), ctx);
    dispatchClick(root.querySelector('[data-row="6"][data-col="1"]'));
    const destination = root.querySelector('[data-row="4"][data-col="3"]');
    assert(destination.classList.contains("destination"));
    dispatchClick(destination);
    assert.deepEqual(calls[0][0], raw);
});

test("CheckersRenderer disables interactions outside human turns", () => {
    const {instance, root} = setupRenderer("renderers/checkers.js", "CheckersRenderer");
    const raw = {kind: "MOVE", path: [[6,1],[5,0]], captures: []};
    instance.render(data(), context([raw], false).ctx);
    assert.equal(root.querySelectorAll(".selectable").length, 0);
});

test("Checkers board fixes all ten row and column tracks", () => {
    const css = fs.readFileSync(
        path.join(__dirname, "../../interface/static/style/games/checkers.css"),
        "utf8",
    );
    assert.match(
        css,
        /grid-template:\s*repeat\(10,\s*minmax\(0,\s*1fr\)\)\s*\/\s*repeat\(10,\s*minmax\(0,\s*1fr\)\)/,
    );
    assert.match(css, /\.checkers-square\s*\{[^}]*min-height:\s*0/s);
});
