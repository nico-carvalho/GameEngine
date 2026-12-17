const {test, expect, start, turn, column} = require("./fixtures");

const boards = {
    four_in_a_row: ".fiar-grid",
    checkers: ".checkers-board",
    kingdomino: ".kd-board",
    schotten_totten: ".st-frontier",
    odin: ".odin-player",
    solitaire: ".sol-stock",
    solitaire_legacy: ".sol-stock",
};

test("@p0 the manifest and all shipped boards agree", async ({page, origin}) => {
    for (const [game, board] of Object.entries(boards)) {
        await test.step(game + " seed 19", async () => {
            await start(page, origin, game);
            const keys = await page.locator("#game-select option").evaluateAll(opts => opts.map(o => o.value));
            expect(keys.sort()).toEqual(Object.keys(boards).sort());
            await expect(page.locator("#game-canvas " + board).first()).toBeVisible();
            await expect(page.locator("#action-bar button").first()).toBeEnabled();
        });
    }
});

test("@p0 four_in_a_row seed 19 plays, undoes, wins and starts over", async ({page, origin}) => {
    const revisions = [];
    page.on("websocket", ws => ws.on("framereceived", ({payload}) => {
        const msg = JSON.parse(payload);
        if (msg.type === "state_update") revisions.push(msg.revision);
    }));
    await start(page, origin, "four_in_a_row");
    await column(page, 3).click();
    await test.step("first click reaches Python and updates the board", async () => {
        await turn(page, 1);
        await expect(page.locator(".fiar-disc")).toHaveCount(1);
        await expect(page.locator(".fiar-hud")).toContainText("Current: P1");
    });
    await page.locator("#undo-btn").click();
    await turn(page, 0);
    await expect(page.locator(".fiar-disc")).toHaveCount(0);
    expect([...new Set(revisions)]).toEqual([0, 1, 2]);
    for (let n = 0; n < 7; n++) {
        await column(page, n % 2).click();
        await turn(page, n + 1);
    }
    await expect(page.locator("#history-list li")).toHaveCount(7);
    await expect(page.locator("#game-over-title")).toHaveText("Player 0 wins!");
    await expect(page.locator("#game-over-body")).toContainText("P0: 1");
    await expect(page.locator("#game-over-body")).toContainText("P1: 0");
    await expect(page.locator(".fiar-col-btn.legal")).toHaveCount(0);
    await page.locator("#new-game-btn").click();
    await page.locator("#start-btn").click();
    await turn(page, 0);
    await expect(column(page, 3)).toBeEnabled();
    await expect(page.locator("#history-list .empty")).toBeVisible();
});

test("@p0 reconnect keeps control and history in the same page", async ({page, origin}) => {
    await start(page, origin, "four_in_a_row");
    await column(page, 0).click();
    await turn(page, 1);
    // Close the live Chromium socket without replacing WebSocket or refreshing the page.
    const cdp = await page.context().newCDPSession(page);
    const {result} = await cdp.send("Runtime.evaluate", {expression: "WebSocket.prototype"});
    const {objects} = await cdp.send("Runtime.queryObjects", {prototypeObjectId: result.objectId});
    const resumed = new Promise(resolve => page.once("websocket", ws => {
        ws.on("framereceived", ({payload}) => {
            if (JSON.parse(payload).type === "state_update") resolve();
        });
    }));
    await cdp.send("Runtime.callFunctionOn", {
        objectId: objects.objectId,
        functionDeclaration: "function () { this.forEach(ws => ws.close()); }",
    });
    await resumed;
    await cdp.detach();
    await expect(page.locator("#history-list .history-turn")).toHaveCount(1);
    await column(page, 2).click();
    await turn(page, 2);
    await expect(page.locator(".fiar-disc")).toHaveCount(2);
});

test("@p0 Odin spectator cannot read hands or take control", async ({browser, page, origin}) => {
    let sid;
    page.on("websocket", ws => ws.on("framereceived", ({payload}) => {
        const msg = JSON.parse(payload);
        if (msg.type === "game_created") sid = msg.session_id;
    }));
    await start(page, origin, "odin");
    await page.locator('#action-bar [data-kind="PLAY"]').first().click();
    await turn(page, 1);
    const spectator = await browser.newPage();
    try {
        await spectator.goto(origin);
        const checks = await spectator.evaluate(async session_id => {
            const socket = new WebSocket("ws://" + location.host + "/ws");
            const send = type => socket.send(JSON.stringify({type, session_id, viewer_pid: 0, revision: 1, action: {}}));
            return new Promise((resolve, reject) => {
                let denied = 0;
                let publicState = false;
                socket.onerror = () => reject(new Error("spectator socket failed"));
                socket.onmessage = ({data}) => {
                    const m = JSON.parse(data);
                    if (m.type === "hello") send("subscribe");
                    if (m.type === "state_update") {
                        publicState = m.viewer_pid === -1 && !m.is_human_turn && m.legal_actions.length === 0 &&
                            m.action_schema.type === "none" && !("owner_token" in m) &&
                            m.render_data.hands.every(h => !("cards" in h)) && m.history.length === 1;
                        send("action");
                        send("undo");
                    }
                    if (m.type === "error" && ++denied === 2) {
                        socket.close();
                        resolve(publicState);
                    }
                };
            });
        }, sid);
        expect(checks).toBe(true);
        await turn(page, 1);
    } finally {
        await spectator.close();
    }
});
