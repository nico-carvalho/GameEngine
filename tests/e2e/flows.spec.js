const fs = require("node:fs/promises");
const {test, expect, start, turn, column} = require("./fixtures");

test("@p1 four_in_a_row seed 19 returns to the human after AI and undo", async ({page, origin}) => {
    await start(page, origin, "four_in_a_row", 19, "heuristic");
    await column(page, 3).click();
    await turn(page, 2);
    await expect(column(page, 1)).toBeEnabled();
    await page.locator("#undo-btn").click();
    await turn(page, 0);
    await expect(page.locator(".fiar-disc")).toHaveCount(0);
    await column(page, 1).click();
    await turn(page, 2);
});

test("@p1 Schotten Totten seed 1 plays through private draws and claims", async ({page, origin}) => {
    await start(page, origin, "schotten_totten", 1);
    const frontier = page.locator(".st-frontier").first();
    for (let n = 0; n < 6; n++) {
        await page.locator(".st-hand-row .clickable").first().click();
        await frontier.click();
        await turn(page, n * 3 + 1);
        if (n < 5) {
            await page.locator('#action-bar [data-kind="PASS_CLAIM"]').click();
            await turn(page, (n + 1) * 3);
        }
    }
    await expect(page.locator("#history-list .chance")).toHaveCount(5);
    await expect(page.locator("#history-list .chance").first()).toContainText("Private draw");
    await frontier.click();
    await turn(page, 17);
    await expect(frontier).toHaveClass(/claimed-by-/);
});

test("@p1 Odin seed 1 plays a pair and keeps a card", async ({page, origin}) => {
    await start(page, origin, "odin", 1);
    for (const name of ["Play 7B", "Play 1Y, 4Y", "Play 8R, 9R"]) {
        await page.locator("#action-bar").getByRole("button", {name, exact:true}).click();
    }
    await expect(page.locator(".odin-hand-header")).toContainText("Pick a card to keep");
    await page.locator(".odin-hand-row .odin-card").first().click();
    await turn(page, 4);
    await expect(page.locator("#history-list li").last()).toContainText("Keep 1Y");
});

test("@p1 Kingdomino seed 19 drafts, rotates and places a tile", async ({page, origin}) => {
    await start(page, origin, "kingdomino");
    for (let n = 0; n < 4; n++) {
        await page.locator(".kd-draft-slot.clickable").first().click();
        await turn(page, n === 3 ? 8 : n + 1);
    }
    await page.locator(".kd-rotate").click();
    await expect(page.locator(".kd-rotate")).toContainText("90°");
    await page.locator(".kd-cell.valid-target").first().click();
    await turn(page, 9);
    await expect(page.locator("#history-list li").last()).toContainText("rot 1");
});

test("@p1 Checkers seed 771 selects between two king paths with identical endpoints", async ({page, origin}) => {
    await start(page, origin, "checkers", 771);
    // Row and column at each endpoint. All 39 moves are unambiguous up to this fork.
    const route = [
        "67-56","32-43","61-50","38-49","69-58","49-45","65-56","45-67","76-58","43-52",
        "63-41","30-52","85-76","52-61","70-52","21-30","50-41","12-21","81-70","34-45",
        "76-65","45-54","65-43","23-34","70-61","34-45","92-81","21-32","43-21","10-50",
        "52-43","14-23","78-67","23-34","72-63","34-92","96-85","27-38","83-72",
    ];
    const square = ([r,c]) => page.locator('.checkers-square[data-row="' + r + '"][data-col="' + c + '"]');
    for (const [index, move] of route.entries()) {
        const [from,to] = move.split("-");
        await square(from).click();
        await square(to).click();
        await turn(page, index + 1);
    }
    await square("92").click();
    await square("96").click();
    await expect(page.locator(".checkers-route")).toHaveCount(2);
    await page.locator(".checkers-route").filter({hasText:"H6"}).click();
    await turn(page, 40);
    await expect(page.locator("#history-list li").last()).toContainText("9,2 × 4,7 × 6,9 × 9,6");
    await expect(square("58").locator(".checkers-piece")).toHaveCount(0);
    await expect(square("67").locator(".checkers-piece")).toHaveCount(1);
});

for (const game of ["solitaire", "solitaire_legacy"]) {
    test("@p1 " + game + " seed 2 checks stock and empty-column rules", async ({page, origin}) => {
        await start(page, origin, game, 2);
        await page.locator(".sol-stock").click();
        await expect(page.locator(".sol-stock")).toHaveAttribute("data-stock-size", "21");
        await page.locator("#undo-btn").click();
        await turn(page, 0);
        const col = i => page.locator('.sol-column[data-col="' + i + '"]');
        await col(0).locator(".sol-card").click();
        await col(5).click();
        await turn(page, 1);
        await expect(col(0).locator(".sol-column-empty")).toBeVisible();
        await col(1).locator(".sol-card").last().click();
        if (game === "solitaire_legacy") {
            await col(0).click();
            await turn(page, 2);
            await expect(col(0).locator(".sol-column-empty")).toHaveCount(0);
        } else {
            await expect(col(0)).not.toHaveClass(/legal-target/);
            await expect(page.locator("#action-bar")).not.toContainText("Column 2 to column 1");
        }
    });
}

test("@p1 Atlas seed 19 filters a real campaign and exports the selected scope", async ({page, origin}) => {
    // Exercise the shipped chart fallback offline. All application data comes from FastAPI.
    await page.route("https://cdn.jsdelivr.net/**", route => route.fulfill({contentType:"text/javascript", body:""}));
    await page.goto(origin + "/analysis");
    await expect(page.locator("#run-select")).toHaveValue("browser-19");
    const rows = page.locator("#decision-explorer .decision-row");
    await expect(rows.first()).toBeVisible();
    const filter = page.locator("#model-filter");
    await filter.selectOption("random");
    await expect(page.locator("#export-json")).toBeEnabled();
    await filter.selectOption("heuristic");
    await expect(page.locator("#export-json")).toBeEnabled();
    await expect(rows.first()).toBeVisible();
    const download = async id => {
        const event = page.waitForEvent("download");
        await page.locator(id).click();
        return fs.readFile(await (await event).path(), "utf8");
    };
    await page.evaluate(() => { window.print = () => { document.body.dataset.printed = "yes"; }; });
    await page.locator("#print-report").click();
    await expect(page.locator("body")).toHaveAttribute("data-printed", "yes");
    await page.emulateMedia({media:"print"});
    await expect(page.locator("#summary-cards")).toBeVisible();
    await page.emulateMedia({media:"screen"});
    const json = JSON.parse(await download("#export-json"));
    expect(json.run.run_id).toBe("browser-19");
    expect(json.filter_scope).toMatchObject({model:"heuristic", player_count:2});
    const csv = await download("#export-csv");
    expect(csv).toMatch(/^run_id,model,profile,phase/);
    for (const row of csv.trim().split("\n").slice(1)) expect(row).toMatch(/^"browser-19","heuristic",/);
});
