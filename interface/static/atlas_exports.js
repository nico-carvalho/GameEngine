(function (global) {
  "use strict";

  function exportPayload(atlas) {
    if (atlas.scopeAvailable === false || atlas.acceptedSelection !== atlas.selectionKey()) throw new Error("Selected scope is unavailable");
    const source = atlas.chartPayload || atlas.payload;
    const scope = source.filter_scope || {model: "pooled", profile: "all", phase: "all", player_count: atlas.playerCount};
    const select = value => {
      if (Array.isArray(value)) return value.filter(row => !row || row.player_count == null || row.player_count === atlas.playerCount).map(select);
      if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, select(item)]));
      return value;
    };
    const result = select(source);
    result.run = source.run;
    result.filter_scope = {...scope, player_count: atlas.playerCount};
    if (!source.filter_scope) result.summary_scope = "Full campaign overview; evidence sections use selected player count";
    return result;
  }

  function exportClaims(atlas) {
    if (atlas.scopeAvailable === false || atlas.acceptedSelection !== atlas.selectionKey()) return;
    const data = atlas.exportPayload();
    const scope = data.filter_scope;
    const run_id = data.run?.run_id || atlas.runId;
    const fields = ["run_id", "model", "profile", "phase", "analysis_version", "verified",
      "treatment", "sample_size", "effect_unit", "game_key", "player_count", "question_key",
      "status", "effect", "ci_low", "ci_high", "bias_score", "label"];
    const lines = [fields.join(",")];
    for (const claim of data.claims) {
      const row = {...claim, ...scope, run_id,
        analysis_version: data.run?.provenance?.artifact_versions?.analysis,
        verified: Boolean(data.integrity?.verified),
        treatment: claim.sensitivity?.treatment || claim.question_key,
        effect_unit: claim.sensitivity?.frozen_claim?.effect_unit || data.outcome_schema?.primary?.effect_unit || "win_share"};
      lines.push(fields.map(field => '"' + String(row[field] ?? "").replaceAll('"', '""') + '"').join(","));
    }
    atlas.download(`strategy-${run_id}-${scope.model}-${scope.profile}-${scope.phase}-p${scope.player_count}.csv`, lines.join("\n"), "text/csv");
  }

  function download(name, content, type) {
    const blob = new Blob([content], { type });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = name;
    link.click();
    URL.revokeObjectURL(link.href);
  }

  global.AtlasExports = Object.freeze({ exportPayload, exportClaims, download });
})(globalThis);
