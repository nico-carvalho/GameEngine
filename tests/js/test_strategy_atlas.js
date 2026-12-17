"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { bootstrapDom, loadScript } = require("./helpers/dom");

function setup() {
    const ctx = bootstrapDom();
    ctx.document.body.innerHTML = `
      <select id="run-select"></select><select id="compare-select" multiple></select><button id="export-json"></button><button id="export-csv"></button><button id="print-report"></button><section id="empty-state"></section>
      <div id="atlas-content" hidden><div id="evidence-readiness"></div><div id="summary-cards"></div><div id="bias-score"></div>
      <select id="player-filter"></select><select id="model-filter"></select><select id="budget-filter"></select><select id="phase-filter"></select><div id="initiative-chart"></div><div id="bias-chart"></div><div id="agreement-chart"></div>
      <div id="observed-map"></div><div id="causal-map"></div><div id="difference-map"></div><div id="claims"></div>
      <section id="comparison-panel" hidden><div id="comparison-summary"></div><div id="comparison-initiative"></div><div id="comparison-claims"></div></section></div>`;
    ctx.document.querySelector("#atlas-content").insertAdjacentHTML("beforeend",'<select id="match-filter"></select><div id="decision-explorer"></div>');
    delete globalThis.vegaEmbed;
    loadScript("atlas_api.js");
    loadScript("atlas_charts.js");
    loadScript("atlas_exports.js");
    loadScript("analysis.js");
    return { ...ctx, atlas: new globalThis.StrategyAtlas(ctx.document) };
}

function payload() {
    return {
        run: {spec: {game_key: "four_in_a_row"}}, summary: {matches: 20, intervention_matches: 12, clean_rate: 1, player_counts: [2], models: ["alphabeta", "mcts_trunc_8_fast"], profiles: ["tournament"]},
        initiative: [{player_count: 2, model: "alphabeta", seat: 0, avg_reward: .7}],
        maps: {
            observed: [{player_count: 2, model: "alphabeta", phase: "play", map_bin: "column:3", effect: .2}],
            standardized: [{player_count: 2, map_bin: "column:3", effect: .2}],
            causal_standardized: [{player_count: 2, map_bin: "column:3", effect: .15}],
            difference: [{player_count: 2, map_bin: "column:3", difference: .05}],
        },
        bias: {score: .12, comparisons: [{player_count: 2, model_a: "alphabeta", model_b: "mcts_trunc_8_fast", visitation_tv: .12}], action_agreement: [{player_count: 2, model_a: "alphabeta", model_b: "mcts_trunc_8_fast", agreement: .7}]},
        claims: [{player_count: 2, status: "robust", label: "Center opening is stronger", effect: .15, ci_low: .05, ci_high: .25, evidence_kind: "causal_model_relative", bias_score: .12}],
        representative_matches: [],
    };
}

function deferredFetch() {
    const original = globalThis.fetch;
    const pending = [];
    globalThis.fetch = url => new Promise((resolve, reject) => pending.push({url, resolve, reject}));
    return {pending, restore: () => { globalThis.fetch = original; }};
}

function answer(request, body) {
    request.resolve({ok: true, json: async () => body});
}

for (const staleFailure of [false, true]) {
    test(`Run selection owns display and exports after stale ${staleFailure ? "failure" : "success"}`, async () => {
        const {atlas, document} = setup();
        atlas.render(payload());
        const fetch = deferredFetch();
        try {
            const old = atlas.load("old");
            assert.equal(document.getElementById("export-json").disabled, true);
            assert.throws(() => atlas.exportPayload(), /unavailable/);
            const current = atlas.load("current");
            const selected = payload(); selected.run.run_id = "current"; selected.summary.matches = 31;
            answer(fetch.pending[1], selected); await current;
            if (staleFailure) fetch.pending[0].reject(new Error("old error"));
            else answer(fetch.pending[0], payload());
            await old;
            assert.equal(atlas.runId, "current");
            assert.equal(atlas.exportPayload().run.run_id, "current");
            assert.match(document.getElementById("summary-cards").textContent, /31matches/);
            assert.equal(document.getElementById("export-json").disabled, false);
            assert.equal(document.getElementById("empty-state").hidden, true);
        } finally { fetch.restore(); }
    });

    test(`Comparison selection ignores stale ${staleFailure ? "failure" : "success"}`, async () => {
        const {atlas, document} = setup();
        atlas.runId = "base"; atlas.render(payload());
        const select = document.getElementById("compare-select");
        select.innerHTML = '<option selected value="old">old</option><option value="current">current</option>';
        const fetch = deferredFetch();
        const comparison = id => ({run_ids: ["base", id], runs: [{summary: {matches: 9}}], initiative: [], claims: []});
        try {
            const old = atlas.loadComparison();
            select.options[0].selected = false; select.options[1].selected = true;
            const current = atlas.loadComparison();
            answer(fetch.pending[1], comparison("current")); await current;
            if (staleFailure) fetch.pending[0].reject(new Error("old comparison failed"));
            else answer(fetch.pending[0], comparison("old"));
            await old;
            assert.equal(atlas.comparisonPayload.run_ids[1], "current");
            select.options[1].selected = false;
            await atlas.loadComparison();
            assert.equal(document.getElementById("comparison-panel").hidden, true);
        } finally { fetch.restore(); }
    });

    test(`Match detail ignores stale ${staleFailure ? "failure" : "success"}`, async () => {
        const {atlas, document} = setup();
        atlas.runId = "base"; atlas.render(payload());
        const fetch = deferredFetch();
        const detail = label => ({match: {treatment_actions_json: label}, decisions: []});
        try {
            const old = atlas.loadMatch("old");
            const current = atlas.loadMatch("current");
            answer(fetch.pending[1], detail("current opening")); await current;
            if (staleFailure) fetch.pending[0].reject(new Error("old detail failed"));
            else answer(fetch.pending[0], detail("old opening"));
            await old;
            assert.match(document.getElementById("decision-explorer").textContent, /current opening/);
            assert.doesNotMatch(document.getElementById("decision-explorer").textContent, /old/);
        } finally { fetch.restore(); }
    });
}

test("Run/filter changes invalidate pending detail, comparison and export scope", async () => {
    const {atlas, document} = setup();
    atlas.runId = "base"; atlas.render(payload());
    document.getElementById("compare-select").innerHTML = '<option selected value="other">other</option>';
    const fetch = deferredFetch();
    try {
        const detail = atlas.loadMatch("old-match");
        const comparison = atlas.loadComparison();
        const run = atlas.load("current");
        answer(fetch.pending[2], payload()); await run;
        fetch.pending[1].reject(new Error("obsolete compare")); await comparison;
        answer(fetch.pending[0], {match: {treatment_actions_json: "obsolete"}}); await detail;
        assert.equal(document.getElementById("comparison-panel").hidden, true);
        assert.doesNotMatch(document.getElementById("decision-explorer").textContent, /obsolete/);
        const oldDetail = atlas.loadMatch("new-match");
        atlas.model = "alphabeta";
        const filtered = atlas.refreshCharts();
        assert.throws(() => atlas.exportPayload(), /unavailable/);
        const selected = payload(); selected.summary.matches = 7;
        answer(fetch.pending[4], selected); await filtered;
        answer(fetch.pending[3], {match: {treatment_actions_json: "old scope"}}); await oldDetail;
        assert.equal(atlas.exportPayload().summary.matches, 7);
        assert.doesNotMatch(document.getElementById("decision-explorer").textContent, /old scope/);
    } finally { fetch.restore(); }
});

test("A failed selected run clears the old display and keeps exports disabled", async () => {
    const {atlas, document} = setup(); atlas.render(payload());
    const fetch = deferredFetch();
    try {
        const task = atlas.load("unavailable");
        fetch.pending[0].reject(new Error("network down")); await task;
        assert.equal(document.getElementById("atlas-content").hidden, true);
        assert.equal(document.getElementById("export-json").disabled, true);
        assert.match(document.getElementById("empty-state").textContent, /network down/);
        assert.throws(() => atlas.exportPayload(), /unavailable/);
    } finally { fetch.restore(); }
});

test("StrategyAtlas renders summary, maps, bias, and claims without Vega", () => {
    const { atlas, document } = setup();
    atlas.render(payload());
    assert.match(document.querySelector("#summary-cards").textContent, /20/);
    assert.match(document.querySelector("#bias-score").textContent, /12.0%/);
    assert.equal(document.querySelectorAll("#observed-map .heat-cell").length, 1);
    assert.match(document.querySelector("#claims").textContent, /Center opening/);
    assert.match(document.querySelector("#claims").textContent, /15.0 percentage points/);
    assert.match(document.querySelector("#claims").textContent, /confirmatory/);
    assert.equal(document.querySelectorAll("#model-filter option").length, 3);
    assert.equal(document.querySelectorAll("#budget-filter option").length, 2);
    assert.equal(document.querySelectorAll("#phase-filter option").length, 2);
    assert.equal(document.querySelector("#atlas-content").hidden, false);
    assert.match(document.querySelector("#evidence-readiness").textContent, /Smoke-test/);
});

test("StrategyAtlas explains sparse smoke-test evidence instead of rendering blanks", () => {
    const { atlas, document } = setup();
    const sparse = payload();
    sparse.summary.matches = 8;
    sparse.summary.models = ["heuristic"];
    sparse.maps = {observed: [], standardized: [], causal: [], causal_standardized: [], difference: []};
    sparse.bias = {score: 0, comparisons: [], action_agreement: []};
    sparse.claims = [];
    atlas.render(sparse);
    assert.match(document.querySelector("#evidence-readiness").textContent, /Atlas is working/);
    assert.match(document.querySelector("#bias-score").textContent, /not estimable/);
    assert.match(document.querySelector("#observed-map").textContent, /No estimate/);
    assert.match(document.querySelector("#claims").textContent, /expected for a smoke-test/);
    assert.match(document.querySelector("#decision-explorer").textContent, /No representative match/);
});

test("StrategyAtlas loads the run catalogue and first run", async () => {
    const { atlas, document } = setup();
    const originalFetch = globalThis.fetch;
    const calls = [];
    globalThis.fetch = async (url) => {
        calls.push(url);
        return {
            ok: true,
            json: async () => url === "/api/strategy/runs"
                ? {runs: [{run_id: "run-a", spec: {game_key: "four_in_a_row"}}]}
                : payload(),
        };
    };
    try {
        await atlas.start();
    } finally {
        globalThis.fetch = originalFetch;
    }
    assert.deepEqual(calls, ["/api/strategy/runs", "/api/strategy/runs/run-a"]);
    assert.equal(document.querySelector("#run-select").value, "run-a");
    assert.equal(document.querySelectorAll("#compare-select option").length, 0);
    assert.equal(document.querySelector("#atlas-content").hidden, false);
});

test("Comparison selector only offers runs of the active game", () => {
    const { atlas, document } = setup();
    atlas.runs = [
        {run_id: "four-a", spec: {game_key: "four_in_a_row"}},
        {run_id: "checkers-a", spec: {game_key: "checkers"}},
        {run_id: "four-b", spec: {game_key: "four_in_a_row"}},
    ];
    atlas.runId = "four-a";
    atlas.updateComparisonOptions("four_in_a_row");
    const options = document.querySelectorAll("#compare-select option");
    assert.equal(options.length, 1);
    assert.equal(options[0].value, "four-b");
});

test("Decision explorer renders forced actions, regret, continuations, and PV", async () => {
    const { atlas, document } = setup();
    atlas.runId = "run-a";
    const originalFetch = globalThis.fetch;
    globalThis.fetch = async () => ({
        ok: true,
        json: async () => ({
            match: {treatment_actions_json: '[["DROP",3]]'},
            decisions: [{
                turn: 0,
                player_id: 0,
                action_family: "center_attack",
                action_json: '["DROP",3]',
                legal_count: 7,
                empirical_regret: 0.125,
                search: {principal_variation: [["DROP", 3], ["DROP", 2]]},
                continuation_estimates: [{
                    action: ["DROP", 3],
                    avg_reward: 0.4,
                    model_avg_reward: 0.75,
                }],
            }],
        }),
    });
    try {
        await atlas.loadMatch("match-a");
    } finally {
        globalThis.fetch = originalFetch;
    }
    const explorer = document.querySelector("#decision-explorer").textContent;
    assert.match(explorer, /Forced opening/);
    assert.match(explorer, /regret 0.125/);
    assert.match(explorer, /0.750/);
    assert.match(explorer, /PV \[\["DROP",3\],\["DROP",2\]\]/);
});


test("Loading a run resets filter state and Checkers uses only actual squares", () => {
    const {atlas, document} = setup();
    atlas.model = "alphabeta";
    atlas.profile = "interactive";
    atlas.phase = "old-phase";
    const data = payload();
    data.run.spec.game_key = "checkers";
    data.maps.standardized = [{player_count: 2, map_bin: "square:5,0", effect: .2}];
    atlas.render(data);
    assert.equal(atlas.model, "pooled");
    assert.equal(atlas.profile, "all");
    assert.equal(atlas.phase, "all");
    const cells = document.querySelectorAll("#observed-map .heat-cell");
    assert.equal(cells.length, 1);
    assert.equal(cells[0].style.gridRow, "6");
    assert.equal(cells[0].style.gridColumn, "1");
});

test("Filtered charts retain server-computed effect, uncertainty and count together", async () => {
    const {atlas} = setup();
    atlas.render(payload());
    atlas.runId = "filtered-run";
    atlas.model = "alphabeta";
    atlas.profile = "tournament";
    atlas.phase = "play";
    const scoped = payload();
    scoped.maps.standardized = [{player_count: 2, map_bin: "column:3", effect: .7,
        ci_low: .2, ci_high: .9, independent_blocks: 17, models: {"alphabeta@tournament": .7}}];
    const originalFetch = globalThis.fetch;
    const maps = {};
    atlas.strategyMap = (id, rows) => { maps[id] = rows; };
    globalThis.fetch = async (url) => {
        assert.match(url, /model=alphabeta&profile=tournament&phase=play/);
        return {ok: true, json: async () => scoped};
    };
    try {
        await atlas.refreshCharts();
    } finally {
        globalThis.fetch = originalFetch;
    }
    assert.equal(maps["observed-map"][0].effect, .7);
    assert.equal(maps["observed-map"][0].ci_low, .2);
    assert.equal(maps["observed-map"][0].ci_high, .9);
    assert.equal(maps["observed-map"][0].independent_blocks, 17);
});


test("Player-filtered summary and JSON/CSV export share the returned scope", async () => {
    const {atlas, document} = setup();
    const original = payload();
    original.summary.player_counts = [2, 3];
    atlas.render(original);
    atlas.runId = "scope";
    atlas.playerCount = 3;
    const selected = payload();
    selected.summary = {...selected.summary, matches: 7, player_counts: [3]};
    selected.filter_scope = {player_count: 3, model: "pooled", profile: "all", phase: "all"};
    selected.claims = [{...selected.claims[0], player_count: 3, status: "exploratory"}];
    selected.maps.standardized = [{player_count: 3, map_bin: "column:3", effect: .5, ci_low: .1, ci_high: .8, independent_blocks: 7}];
    const fetchBefore = globalThis.fetch;
    globalThis.fetch = async url => {
        assert.match(url, /player_count=3/);
        return {ok: true, json: async () => selected};
    };
    try { await atlas.refreshCharts(); } finally { globalThis.fetch = fetchBefore; }
    assert.match(document.querySelector("#summary-cards").textContent, /7matches/);
    assert.match(document.querySelector("#evidence-readiness").textContent, /3 players/);
    const exported = atlas.exportPayload();
    assert.equal(exported.summary.matches, 7);
    assert.equal(exported.filter_scope.player_count, 3);
    assert.equal(exported.maps.standardized[0].independent_blocks, 7);
    let csv;
    atlas.download = (_name, content) => { csv = content; };
    atlas.exportClaims();
    assert.match(csv, /3/);
    assert.match(csv, /run_id,model,profile,phase,analysis_version,verified,treatment,sample_size,effect_unit/);
    assert.match(csv, /"pooled","all","all"/);
    assert.doesNotMatch(csv, /robust/);
});

test("Failed filter requests hide old evidence and disable exports", async () => {
    const {atlas, document} = setup();
    atlas.render(payload()); atlas.runId = "failure";
    const before = globalThis.fetch;
    globalThis.fetch = async () => ({ok: false, json: async () => ({error: "unsupported historical scope"})});
    try { await atlas.refreshCharts(); } finally { globalThis.fetch = before; }
    assert.equal(document.querySelector("#export-json").disabled, true);
    assert.equal(document.querySelector("#claims").textContent, "");
    assert.equal(document.querySelector("#observed-map").textContent, "");
    assert.match(document.querySelector("#evidence-readiness").textContent, /unavailable/);
    assert.throws(() => atlas.exportPayload(), /unavailable/);
});

test("Stale filter responses cannot overwrite the latest scope", async () => {
    const {atlas} = setup(); atlas.render(payload()); atlas.runId = "stale";
    const before = globalThis.fetch;
    const pending = [];
    globalThis.fetch = () => new Promise(resolve => pending.push(resolve));
    try {
        atlas.playerCount = 2; const old = atlas.refreshCharts();
        atlas.playerCount = 3; const current = atlas.refreshCharts();
        const selected = payload(); selected.summary.matches = 3;
        pending[1]({ok: true, json: async () => selected}); await current;
        pending[0]({ok: true, json: async () => payload()}); await old;
        assert.equal(atlas.chartPayload.summary.matches, 3);
    } finally { globalThis.fetch = before; }
});
