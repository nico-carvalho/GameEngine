"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { spawnSync } = require("node:child_process");

const root = path.resolve(__dirname, "..");
function files(directory) {
    return fs.readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
        const target = path.join(directory, entry.name);
        return entry.isDirectory() ? files(target) : /\.(?:js|cjs)$/.test(entry.name) ? [target] : [];
    });
}

const targets = ["interface/static", "tests/js", "tests/e2e", "tests/support", "tools"]
    .flatMap(folder => files(path.join(root, folder)));
for (const target of targets) {
    const result = spawnSync(process.execPath, ["--check", target], { stdio: "inherit" });
    if (result.error) throw result.error;
    if (result.status !== 0) process.exit(result.status || 1);
}
console.log(`JavaScript syntax passed: ${targets.length} files`);
