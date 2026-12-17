const { test: base, expect } = require("@playwright/test");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { writeFile } = require("node:fs/promises");
const { createInterface } = require("node:readline");
const path = require("node:path");

const test = base.extend({
    origin: [async ({}, use) => {
        const root = path.resolve(__dirname, "../..");
        const server = spawn(process.env.PYTHON || "python", ["tests/e2e/serve.py"], {
            cwd: root, windowsHide: true, stdio: ["pipe", "pipe", "inherit"],
            env: {...process.env, PYTHONPATH: root, PYTHONUTF8: "1"},
        });
        const exited = once(server, "exit");
        const lines = createInterface({input: server.stdout});
        try {
            const url = await Promise.race([
                once(lines, "line").then(([line]) => line),
                exited.then(() => null),
            ]);
            if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(url)) throw new Error("Uvicorn failed to start");
            await use(url);
        } finally {
            if (server.exitCode === null) server.stdin.end("stop\n");
            const timer = setTimeout(() => server.kill(), 12000);
            const [code] = await exited;
            clearTimeout(timer);
            expect(code).toBe(0);
        }
    }, {scope: "worker", timeout: 60000}],

    // Only retain diagnostic fields, never session IDs, tokens, hands or raw frames.
    monitor: [async ({page, origin}, use, info) => {
        const errors = [];
        const events = [];
        page.on("pageerror", e => errors.push(e.name));
        page.on("console", m => {
            const url = m.location().url;
            if (m.type() === "error" && url !== origin + "/favicon.ico") {
                errors.push("console error in " + (url.split("?")[0].split("/").pop() || "page") +
                    " line " + m.location().lineNumber);
            }
        });
        page.on("response", r => {
            if (r.url().startsWith(origin) && r.status() >= 400) errors.push(r.status());
        });
        page.on("requestfailed", r => {
            if (r.url().startsWith(origin) && r.failure()?.errorText !== "net::ERR_ABORTED")
                errors.push(r.resourceType());
        });
        page.on("websocket", ws => {
            ws.on("framereceived", ({payload}) => {
                let message;
                try {
                    message = JSON.parse(payload);
                } catch {
                    errors.push("Invalid WebSocket JSON");
                    return;
                }
                const {type, game, turn, revision} = message;
                events.push({type, game, turn, revision});
            });
        });
        await use();
        if (info.status !== info.expectedStatus || errors.length) {
            const file = info.outputPath("events.json");
            await writeFile(file, JSON.stringify({test: info.title, errors, events}, null, 2));
            await info.attach("events", {path: file, contentType: "application/json"});
        }
        expect(errors).toEqual([]);
    }, {auto: true}],
});

async function start(page, origin, game, seed = 19, opponent = "human") {
    await page.goto(origin);
    await page.locator("#game-select").selectOption(game);
    const second = page.locator('[data-seat-idx="1"]');
    if (await second.count()) await second.selectOption(opponent);
    await page.locator("#seed-input").fill(String(seed));
    await page.locator("#start-btn").click();
    await expect(page.locator("#turn-label")).toHaveText("Turn 0");
}

const turn = (page, n) => expect(page.locator("#turn-label")).toHaveText("Turn " + n);
const column = (page, n) => page.locator('.fiar-col-btn[data-col="' + n + '"]');

module.exports = {test, expect, start, turn, column};
