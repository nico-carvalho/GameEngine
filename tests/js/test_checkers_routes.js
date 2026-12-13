const test = require("node:test");
const assert = require("node:assert/strict");
const {setupRenderer, dispatchClick} = require("./helpers/dom.js");

test("ambiguous king routes submit either complete capture path", () => {
    const {instance, root} = setupRenderer("renderers/checkers.js", "CheckersRenderer");
    const board = Array.from({length:10}, () => Array(10).fill(0));
    board[3][0] = 3;
    const actions = [
        {kind:"MOVE",path:[[3,0],[7,4],[3,8],[1,6]],captures:[[6,3],[6,5],[2,7]]},
        {kind:"MOVE",path:[[3,0],[8,5],[4,9],[1,6]],captures:[[6,3],[5,8],[2,7]]}
    ];
    const calls = [];
    for (let i=0; i<2; i++) {
        instance.render({board}, {isHumanTurn:true,legalActions:actions.map(raw=>({raw})),onAction:x=>calls.push(x)});
        for (const [row,col] of [[3,0],[1,6]]) dispatchClick(root.querySelector('[data-row="'+row+'"][data-col="'+col+'"]'));
        const choices = root.querySelectorAll(".checkers-route");
        assert.equal(choices.length, 2);
        dispatchClick(choices[i]);
    }
    assert.deepEqual(JSON.parse(JSON.stringify(calls)),actions);
});
