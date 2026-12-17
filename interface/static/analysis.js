(function (global) {
  "use strict";

  const {AtlasApi, AtlasCharts, AtlasExports} = global;

  class StrategyAtlas {
    constructor(root = document) {
      this.root = root;
      this.payload = null;
      this.comparisonPayload = null;
      this.playerCount = null;
      this.runId = null;
      this.model = "pooled";
      this.profile = "all";
      this.phase = "all";
      this.runs = [];
      this.runRequest = null;
      this.comparisonRequest = null;
      this.matchRequest = null;
      this.scopeAvailable = false;
    }

    setExports(available) {
      this.scopeAvailable = available;
      for (const id of ["export-json", "export-csv", "print-report"]) {
        const control = this.root.getElementById(id);
        if (control) control.disabled = !available;
      }
    }

    invalidateDetails() {
      this.matchRequest = null;
      const root = this.root.getElementById("decision-explorer");
      if (root) root.innerHTML = "";
    }

    selectionKey() {
      return JSON.stringify([this.runId, this.model, this.profile, this.phase, this.playerCount]);
    }

    async start() {
      const body = await AtlasApi.runs();
      const select = this.root.getElementById("run-select");
      const comparison = this.root.getElementById("compare-select");
      this.runs = body.runs || [];
      select.innerHTML = "";
      if (comparison) comparison.innerHTML = "";
      for (const run of this.runs) {
        const option = document.createElement("option");
        option.value = run.run_id;
        option.textContent = `${run.spec.game_key} / ${run.run_id}`;
        select.appendChild(option);
      }
      if (!select.value) return;
      select.addEventListener("change", () => this.load(select.value));
      if (comparison) {
        comparison.addEventListener("change", () => this.loadComparison());
      }
      await this.load(select.value);
    }

    async load(runId) {
      const request = {};
      this.runRequest = request;
      this.runId = runId;
      this.filterRequest = null;
      this.comparisonRequest = null;
      this.comparisonPayload = null;
      this.invalidateDetails();
      this.payload = null;
      this.chartPayload = null;
      this.setExports(false);
      this.root.getElementById("atlas-content").hidden = true;
      const empty = this.root.getElementById("empty-state");
      empty.hidden = false;
      empty.textContent = "Loading selected run…";
      const panel = this.root.getElementById("comparison-panel");
      if (panel) panel.hidden = true;
      try {
        const payload = await AtlasApi.run(runId);
        if (this.runRequest !== request || this.runId !== runId) return;
        this.render(payload);
        this.updateComparisonOptions(payload.run.spec.game_key);
        await this.loadComparison();
      } catch (error) {
        if (this.runRequest !== request || this.runId !== runId) return;
        this.setExports(false);
        empty.textContent = `Selected run unavailable: ${error.message}`;
      }
    }

    updateComparisonOptions(gameKey) {
      const select = this.root.getElementById("compare-select");
      if (!select) return;
      const selected = new Set(
        Array.from(select.selectedOptions || []).map((option) => option.value),
      );
      select.innerHTML = "";
      for (const run of this.runs) {
        if (run.run_id === this.runId || run.spec.game_key !== gameKey) continue;
        const option = document.createElement("option");
        option.value = run.run_id;
        option.textContent = run.run_id;
        option.selected = selected.has(run.run_id);
        select.appendChild(option);
      }
    }

    async loadComparison() {
      const select = this.root.getElementById("compare-select");
      const panel = this.root.getElementById("comparison-panel");
      if (!select || !panel) return;
      const selected = Array.from(select.selectedOptions || []).map(
        (option) => option.value,
      );
      const runIds = [...new Set([this.runId, ...selected].filter(Boolean))];
      const request = {};
      this.comparisonRequest = request;
      this.comparisonPayload = null;
      panel.hidden = true;
      if (runIds.length < 2) {
        this.comparisonPayload = null;
        panel.hidden = true;
        return;
      }
      try {
        const payload = await AtlasApi.compare(runIds);
        if (this.comparisonRequest !== request) return;
        this.comparisonPayload = payload;
        this.renderComparison(payload);
      } catch (error) {
        if (this.comparisonRequest !== request) return;
        panel.hidden = false;
        this.root.getElementById("comparison-summary").textContent = `Comparison unavailable: ${error.message}`;
        this.root.getElementById("comparison-initiative").innerHTML = "";
        this.root.getElementById("comparison-claims").innerHTML = "";
      }
    }

    render(payload) {
      this.payload = payload;
      this.chartPayload = null;
      this.scopeAvailable = true;
      this.filterRequest = null;
      this.model = "pooled";
      this.profile = "all";
      this.phase = "all";
      this.root.getElementById("empty-state").hidden = true;
      this.root.getElementById("atlas-content").hidden = false;
      const counts = payload.summary.player_counts || [];
      this.playerCount = counts[0];
      this.acceptedSelection = this.selectionKey();

      const playerFilter = this.root.getElementById("player-filter");
      playerFilter.innerHTML = "";
      for (const count of counts) {
        const option = document.createElement("option");
        option.value = count;
        option.textContent = String(count);
        playerFilter.appendChild(option);
      }
      playerFilter.onchange = () => {
        this.playerCount = Number(playerFilter.value);
        this.refreshCharts();
        if (this.comparisonPayload) this.renderComparison(this.comparisonPayload);
      };

      const modelFilter = this.root.getElementById("model-filter");
      modelFilter.innerHTML = '<option value="pooled">Pooled models</option>';
      for (const model of payload.summary.models) {
        const option = document.createElement("option");
        option.value = model;
        option.textContent = model;
        modelFilter.appendChild(option);
      }
      modelFilter.onchange = () => {
        this.model = modelFilter.value;
        this.refreshCharts();
      };

      const budgetFilter = this.root.getElementById("budget-filter");
      if (budgetFilter) {
        budgetFilter.innerHTML = '<option value="all">All budgets</option>';
        for (const profile of payload.summary.profiles || []) {
          const option = document.createElement("option");
          option.value = profile;
          option.textContent = profile;
          budgetFilter.appendChild(option);
        }
        budgetFilter.onchange = () => {
          this.profile = budgetFilter.value;
        this.refreshCharts();
        };
      }

      const phases = [...new Set(payload.maps.observed.map((row) => row.phase))].sort();
      const phaseFilter = this.root.getElementById("phase-filter");
      phaseFilter.innerHTML = '<option value="all">All phases</option>';
      for (const phase of phases) {
        const option = document.createElement("option");
        option.value = phase;
        option.textContent = phase;
        phaseFilter.appendChild(option);
      }
      phaseFilter.onchange = () => {
        this.phase = phaseFilter.value;
        this.refreshCharts();
      };

      this.root.getElementById("export-json").onclick = () =>
        this.download(
          "strategy-atlas.json",
          JSON.stringify(this.exportPayload(), null, 2),
          "application/json",
        );
      this.root.getElementById("export-csv").onclick = () => this.exportClaims();
      this.root.getElementById("print-report").onclick = () => global.print();
      this.setExports(true);
      this.renderSummary();
      this.renderCharts();
      this.renderClaims();
      this.renderMatches();
    }

    renderComparison(payload) {
      const panel = this.root.getElementById("comparison-panel");
      if (!panel) return;
      panel.hidden = false;
      const matches = payload.runs.reduce(
        (total, run) => total + run.summary.matches,
        0,
      );
      this.root.getElementById("comparison-summary").textContent =
        `${payload.run_ids.length} immutable runs / ${matches} matches`;
      this.chart(
        "comparison-initiative",
        payload.initiative
          .filter((row) => row.player_count === this.playerCount)
          .map((row) => ({
            ...row,
            success_rate: row.top_rank_rate ?? row.avg_reward,
          })),
        "run_id",
        "success_rate",
        "seat",
      );
      const root = this.root.getElementById("comparison-claims");
      root.innerHTML = "";
      for (const claim of payload.claims.filter(
        (row) => row.player_count === this.playerCount,
      )) {
        const row = document.createElement("div");
        row.className = "decision-row";
        row.textContent = `${claim.run_id} / ${claim.status} / ${claim.label} / ${Number(claim.effect).toFixed(3)}`;
        root.appendChild(row);
      }
    }

    renderSummary() {
      const payload = this.chartPayload || this.payload;
      const summary = payload.summary;
      const scope = payload.filter_scope;
      const scopeLabel = payload.historical ? "Historical artifact; current confirmation is unavailable. "
        : scope ? `Exploratory selection: ${scope.player_count ?? "all"} players / ${scope.model ?? "pooled"} / ${scope.profile ?? "all"} / ${scope.phase ?? "all"}. `
        : "Full campaign overview (all player counts). ";
      const readiness = this.root.getElementById("evidence-readiness");
      const samplingPlan = String(
        payload.run?.spec?.metadata?.sampling_plan || "",
      );
      const isSmoke = samplingPlan.includes("smoke") || summary.matches < 100;
      if (readiness) {
        readiness.className = `evidence-readiness${isSmoke ? " warning" : ""}`;
        readiness.textContent = scopeLabel + (isSmoke
          ? `Smoke-test / very small sample (${summary.matches} matches): the Atlas is working, but empty or near-zero estimates are not strategic conclusions. Run more paired games before interpreting them.`
          : `${summary.matches} matches are available. Interpret effects together with their confidence interval, model sensitivity and forced-move replication.`);
      }
      this.root.getElementById("summary-cards").innerHTML =
        `<div class="metric-grid"><div class="metric"><strong>${summary.matches}</strong>matches</div>` +
        `<div class="metric"><strong>${summary.intervention_matches}</strong>interventions</div>` +
        `<div class="metric"><strong>${(100 * summary.clean_rate).toFixed(1)}%</strong>clean</div>` +
        `<div class="metric"><strong>${summary.models.length}</strong>models</div></div>`;
      const outcome = payload.outcome_schema?.primary;
      if (outcome) {
        this.root.getElementById("summary-cards").insertAdjacentHTML(
          "beforeend",
          `<p><strong>Primary outcome: ${outcome.label}.</strong> ${outcome.interpretation}</p>`,
        );
      }
      const recommendations = (payload.recommendations || [])
        .map((claim) => `<li>${claim.label}</li>`)
        .join("");
      if (recommendations) {
        this.root.getElementById("summary-cards").insertAdjacentHTML(
          "beforeend",
          `<ol class="recommendations">${recommendations}</ol>`,
        );
      } else {
        this.root.getElementById("summary-cards").insertAdjacentHTML(
          "beforeend",
          '<p class="no-data">No validated recommendation in this run yet.</p>',
        );
      }
      const comparisons = payload.bias?.comparisons || [];
      const biasRoot = this.root.getElementById("bias-score");
      if (!comparisons.length) {
        biasRoot.innerHTML = '<p class="no-data">Model bias is not estimable: this run does not contain a comparable pair of models.</p>';
      } else {
        const score = Number(payload.bias.score || 0);
        biasRoot.innerHTML =
          `<strong>${(100 * score).toFixed(1)}%</strong> average visitation divergence` +
          `<div class="bias-meter"><i class="bias-marker" style="left:${Math.min(100, score * 100)}%"></i></div>`;
      }
    }

    async refreshCharts() {
      if (!this.payload) return;
      const request = {key: this.selectionKey()};
      this.filterRequest = request;
      this.invalidateDetails();
      this.setExports(false);
      try {
        const payload = await AtlasApi.filtered(this);
        if (this.filterRequest !== request || this.selectionKey() !== request.key) return;
        this.chartPayload = payload;
        this.renderSummary();
        this.renderCharts();
        this.renderClaims();
        this.renderMatches();
        this.acceptedSelection = request.key;
        this.setExports(true);
      } catch (error) {
        if (this.filterRequest !== request || this.selectionKey() !== request.key) return;
        const readiness = this.root.getElementById("evidence-readiness");
        if (readiness) readiness.textContent = `Selection unavailable: ${error.message}. Previous results are hidden; select a supported scope.`;
        ["observed-map", "causal-map", "difference-map", "initiative-chart", "bias-chart", "agreement-chart", "family-chart", "feature-chart", "bias-score", "claims", "match-filter", "decision-explorer", "summary-cards"].forEach(id => {
          const element = this.root.getElementById(id);
          if (element) element.innerHTML = "";
        });
        this.chartPayload = null;
      }
    }

    exportPayload() {
      return AtlasExports.exportPayload(this);
    }

    renderCharts() {
      return AtlasCharts.renderCharts(this);
    }

    strategyMap(id, values, field) {
      return AtlasCharts.strategyMap(this, id, values, field);
    }

    chart(id, values, x, y, color) {
      return AtlasCharts.chart(this, id, values, x, y, color);
    }

    emptyState(id, message) {
      return AtlasCharts.emptyState(this, id, message);
    }

    renderClaims() {
      const root = this.root.getElementById("claims");
      root.innerHTML = "";
      const claims = ((this.chartPayload || this.payload).claims || []).filter(
        (row) => row.player_count === this.playerCount,
      );
      if (!claims.length) {
        root.innerHTML = '<p class="no-data">No strategic claim passes the reporting threshold for this run. This is expected for a smoke-test.</p>';
        return;
      }
      for (const claim of claims) {
        const card = document.createElement("article");
        card.className = `claim ${claim.status}`;
        const statusLabels = {
          robust: "confirmatory",
          model_sensitive: "model-sensitive: tested policies disagree",
          evidence_conflict:
            "conflicting: observational and forced-opening evidence disagree",
          correlational: "correlational only",
          rejected: "not supported",
          exploratory: "exploratory: replication still required",
        };
        const evidenceLabels = {
          observed: "observational",
          paired_observed: "paired observational; seat was not randomized",
          standardized: "standardized observational",
          causal_model_relative: "paired forced-opening; policy-relative",
          solver_backed: "solver-backed",
        };
        const models = Object.entries(claim.model_effects || {})
          .map(
            ([model, effect]) =>
              `${model}: ${(100 * Number(effect)).toFixed(1)} percentage points`,
          )
          .join(" / ");
        const limitations = (claim.limitations || []).join(" ");
        const bias =
          claim.bias_score == null
            ? "model bias N/A"
            : `model bias ${(100 * claim.bias_score).toFixed(1)}%`;
        card.innerHTML =
          `<strong>${claim.label}</strong><p>Difference ${claim.effect >= 0 ? "+" : ""}${(100 * claim.effect).toFixed(1)} percentage points ` +
          `/ 95% CI [${claim.ci_low == null ? "not estimable" : (100 * claim.ci_low).toFixed(1)}, ${claim.ci_high == null ? "not estimable" : (100 * claim.ci_high).toFixed(1)}]</p>` +
          `<small>${statusLabels[claim.status] || claim.status} / ${evidenceLabels[claim.evidence_kind] || claim.evidence_kind} / n=${claim.sample_size} / ${bias}</small>` +
          `<details><summary>Exact evidence and limitations</summary><p>${models}</p><p>${limitations}</p><pre>${JSON.stringify(claim.sensitivity || {}, null, 2)}</pre></details>`;
        root.appendChild(card);
      }
    }

    renderMatches() {
      this.invalidateDetails();
      const select = this.root.getElementById("match-filter");
      select.innerHTML = "";
      const matches = ((this.chartPayload || this.payload).representative_matches || []).filter(
        (row) => row.player_count === this.playerCount,
      );
      for (const match of matches) {
        const option = document.createElement("option");
        option.value = match.match_id;
        option.textContent = `seed ${match.seed} / ${match.intervention ? match.treatment : "observed"} / winner ${match.winner}`;
        select.appendChild(option);
      }
      select.onchange = () => this.loadMatch(select.value);
      select.disabled = !select.value;
      if (select.value) {
        this.loadMatch(select.value);
      } else {
        this.emptyState(
          "decision-explorer",
          "No representative match is available in this run.",
        );
      }
    }

    async loadMatch(matchId) {
      const root = this.root.getElementById("decision-explorer");
      const request = {runId: this.runId, key: this.selectionKey()};
      this.matchRequest = request;
      root.textContent = "Loading selected match…";
      let body;
      try {
        body = await AtlasApi.match(request.runId, matchId);
        if (this.matchRequest !== request || request.key !== this.selectionKey()) return;
      } catch (error) {
        if (this.matchRequest !== request || request.key !== this.selectionKey()) return;
        root.textContent = `Match unavailable: ${error.message}`;
        return;
      }
      root.innerHTML = "";
      if (
        body.match &&
        (body.match.treatment_actions_json || body.match.treatment_action_json)
      ) {
        const forced = document.createElement("p");
        forced.textContent = `Forced opening: ${body.match.treatment_actions_json || body.match.treatment_action_json}`;
        root.appendChild(forced);
      }
      for (const decision of body.decisions || []) {
        const row = document.createElement("div");
        row.className = "decision-row";
        const searchRegret = decision.search?.estimated_regret;
        const regret = searchRegret ?? decision.empirical_regret;
        const alternatives = decision.search?.action_scores || decision.continuation_estimates || [];
        const principalVariation = decision.search?.principal_variation || [];
        const bestAlternatives = alternatives
          .filter(
            (item) =>
              item.value != null ||
              item.model_avg_reward != null ||
              item.avg_reward != null,
          )
          .sort((first, second) =>
            Number(
              second.value ?? second.model_avg_reward ?? second.avg_reward,
            ) -
            Number(first.value ?? first.model_avg_reward ?? first.avg_reward),
          )
          .slice(0, 3)
          .map(
            (item) =>
              `${JSON.stringify(item.action)}=${Number(item.value ?? item.model_avg_reward ?? item.avg_reward).toFixed(3)}`,
          )
          .join(", ");
        row.innerHTML =
          `<span>#${decision.turn}</span><span>P${decision.player_id}</span>` +
          `<span>${decision.action_family}</span><span>${decision.action_json}</span>` +
          `<span>${decision.legal_count} legal</span>` +
          `<span>regret ${regret == null ? "n/a" : Number(regret).toFixed(3)}</span>` +
          `<span>${bestAlternatives}</span>` +
          `<span>PV ${principalVariation.length ? JSON.stringify(principalVariation) : "n/a"}</span>`;
        root.appendChild(row);
      }
    }

    exportClaims() {
      return AtlasExports.exportClaims(this);
    }

    download(name, content, type) {
      return AtlasExports.download(name, content, type);
    }
  }

  global.StrategyAtlas = StrategyAtlas;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = { StrategyAtlas };
  }
  if (
    typeof document !== "undefined" &&
    document.getElementById("strategy-atlas")
  ) {
    new StrategyAtlas(document).start().catch((error) => {
      document.getElementById("empty-state").textContent = error.message;
    });
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
