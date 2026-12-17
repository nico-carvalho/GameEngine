"use strict";

// Read the same local fixture and its verdict when Edge returns an empty DOM dump.
const { chromium } = require("@playwright/test");

async function main(executablePath, url, width) {
    const browser = await chromium.launch({ executablePath });
    try {
        const page = await browser.newPage({ viewport: { width: Number(width), height: 820 } });
        await page.goto(url);
        console.log(await page.title());
    } finally {
        await browser.close();
    }
}

main(...process.argv.slice(2)).catch(error => {
    console.error(error);
    process.exitCode = 1;
});
