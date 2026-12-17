(function (global) {
  "use strict";

  async function read(path, failure) {
    const response = await fetch("/api/strategy/" + path);
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || failure);
    return payload;
  }

  global.AtlasApi = Object.freeze({
    runs: () => read("runs", "Run list failed"),
    run: id => read(`runs/${id}`, "Run analysis failed"),
    compare: ids => read(`compare?run_ids=${encodeURIComponent(ids.join(","))}`, "Run comparison failed"),
    match: (runId, id) => read(`runs/${runId}/matches/${id}`, "Match detail failed"),
    filtered({runId, model, profile, phase, playerCount}) {
      const query = `model=${encodeURIComponent(model)}&profile=${encodeURIComponent(profile)}&phase=${encodeURIComponent(phase)}&player_count=${playerCount}`;
      return read(`runs/${runId}?${query}`, "Filtered analysis failed");
    },
  });
})(globalThis);
