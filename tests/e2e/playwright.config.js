const { defineConfig } = require("@playwright/test");

module.exports = defineConfig({
    testDir: __dirname,
    outputDir: "../../artifacts/e2e",
    workers: 1,
    retries: 0,
    forbidOnly: !!process.env.CI,
    reporter: "line",
    use: {
        browserName: "chromium",
        channel: process.env.E2E_CHANNEL || undefined,
        actionTimeout: 5000,
        // Raw traces contain owner credentials and private observations.
        trace: "off",
        screenshot: "only-on-failure",
    },
});
