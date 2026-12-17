(function (global) {
  "use strict";

  function renderCharts(atlas) {
    const payload = atlas.chartPayload || atlas.payload;
    const players = atlas.playerCount;
    const matchesInstrument = (instrument) => {
      const [model, profile] = String(instrument).split("@", 2);
      return (
        (atlas.model === "pooled" || model === atlas.model) &&
        (atlas.profile === "all" || profile === atlas.profile)
      );
    };
    // Server recomputes the estimate, uncertainty and sample counts together.
    const selectAggregate = (rows) => rows || [];
    atlas.chart(
      "initiative-chart",
      payload.initiative
        .filter(
          (row) =>
            row.player_count === players &&
            matchesInstrument(row.model),
        )
        .map((row) => ({
          ...row,
          label: row.label || `seat:${row.seat}`,
          success_rate: row.top_rank_rate ?? row.avg_reward,
        })),
      "label",
      "success_rate",
      "model",
    );
    const pooled = true;
    const observed =
      pooled
        ? selectAggregate(payload.maps.standardized, "effect")
        : payload.maps.observed.filter(
            (row) =>
              matchesInstrument(row.model) &&
              (atlas.phase === "all" || row.phase === atlas.phase),
          );
    atlas.strategyMap(
      "observed-map",
      observed.filter((row) => row.player_count === players),
      "effect",
    );
    const causal =
      pooled
        ? selectAggregate(payload.maps.causal_standardized, "effect")
        : payload.maps.causal.filter((row) => matchesInstrument(row.model));
    atlas.strategyMap(
      "causal-map",
      causal.filter((row) => row.player_count === players),
      "effect",
    );
    atlas.strategyMap(
      "difference-map",
      selectAggregate(payload.maps.difference, "difference").filter(
        (row) => row.player_count === players,
      ),
      "difference",
    );
    atlas.chart(
      "bias-chart",
      payload.bias.comparisons.filter(
        (row) =>
          row.player_count === players &&
          matchesInstrument(row.model_a) &&
          matchesInstrument(row.model_b),
      ),
      "model_b",
      "visitation_tv",
      "model_a",
    );
    atlas.chart(
      "agreement-chart",
      (payload.bias.action_agreement || []).filter(
        (row) =>
          row.player_count === players &&
          matchesInstrument(row.model_a) &&
          matchesInstrument(row.model_b),
      ),
      "model_b",
      "agreement",
      "model_a",
    );
    const strategyFamilies = payload.strategy_families || {
      families: [],
      numeric_associations: [],
    };
    atlas.chart(
      "family-chart",
      selectAggregate(strategyFamilies.families, "effect").filter(
        (row) => row.player_count === players,
      ),
      "family",
      "effect",
    );
    atlas.chart(
      "feature-chart",
      selectAggregate(
        strategyFamilies.numeric_associations,
        "correlation",
      ).filter((row) => row.player_count === players),
      "feature",
      "correlation",
    );
  }

  function strategyMap(atlas, id, values, field) {
    const game = atlas.payload.run?.spec?.game_key;
    const prefixes = {
      four_in_a_row: "column:",
      checkers: "square:",
      schotten_totten: "frontier:",
      kingdomino: "placement:",
    };
    if (!values.length) {
      atlas.emptyState(
        id,
        "No estimate for these filters. The run may be too small or may not include the required forced openings.",
      );
      return;
    }
    if (
      !prefixes[game] ||
      !values.some((row) => String(row.map_bin).startsWith(prefixes[game]))
    ) {
      atlas.chart(id, values, "map_bin", field);
      return;
    }
    const root = atlas.root.getElementById(id);
    root.innerHTML = "";
    root.className = `spatial-map map-${game}`;
    const max = Math.max(
      ...values.map((row) => Math.abs(Number(row[field]))),
      0.001,
    );
    for (const row of values) {
      if (!String(row.map_bin).startsWith(prefixes[game])) continue;
      let coordinates = [];
      if (game === "four_in_a_row") {
        const column = Number(row.map_bin.split(":")[1]);
        coordinates = [...new Set([column, 6 - column])];
      } else if (game === "schotten_totten") {
        const column = Number(row.map_bin.split(":")[1]);
        coordinates = [...new Set([column, 8 - column])];
      } else {
        const parts = row.map_bin.split(":")[1].split(",").map(Number);
        coordinates = [parts];
      }
      for (const coordinate of coordinates) {
        const cell = document.createElement("div");
        const value = Number(row[field]);
        const alpha = 0.18 + (0.82 * Math.abs(value)) / max;
        cell.className = "heat-cell";
        cell.style.background =
          value >= 0
            ? `rgba(46,160,67,${alpha})`
            : `rgba(248,81,73,${alpha})`;
        cell.setAttribute(
          "aria-label",
          `${row.map_bin}: ${value.toFixed(3)}`,
        );
        if (Array.isArray(coordinate)) {
          cell.style.gridRow = String(coordinate[0] + 1);
          cell.style.gridColumn = String(coordinate[1] + 1);
        } else {
          cell.style.gridColumn = String(coordinate + 1);
        }
        cell.textContent = value.toFixed(2);
        root.appendChild(cell);
      }
    }
  }

  function chart(atlas, id, values, x, y, color) {
    const element = atlas.root.getElementById(id);
    if (!element) return;
    element.innerHTML = "";
    if (!values.length) {
      atlas.emptyState(
        id,
        "No estimate is available for these filters in the selected run.",
      );
      return;
    }
    if (global.vegaEmbed) {
      const tooltip = [{ field: x }, { field: y }];
      if (color) tooltip.push({ field: color });
      global.vegaEmbed(
        element,
        {
          width: "container",
          height: 220,
          data: { values },
          mark: "bar",
          encoding: {
            x: { field: x, type: "nominal", sort: "-y", axis: { labelAngle: -35 } },
            y: { field: y, type: "quantitative" },
            color: color
              ? { field: color, type: "nominal" }
              : { value: "#58a6ff" },
            tooltip,
          },
          config: {
            background: "transparent",
            axis: { labelColor: "#c9d1d9", titleColor: "#c9d1d9" },
            legend: { labelColor: "#c9d1d9", titleColor: "#c9d1d9" },
          },
        },
        { actions: false },
      );
      return;
    }
    const max = Math.max(...values.map((row) => Math.abs(Number(row[y]))), 0.001);
    element.className = "fallback-chart";
    for (const value of values.slice(0, 30)) {
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML =
        `<span>${value[x]}</span><span class="bar-track">` +
        `<i class="bar" style="width:${(Math.abs(value[y]) / max) * 100}%"></i>` +
        `</span><b>${Number(value[y]).toFixed(3)}</b>`;
      element.appendChild(row);
    }
  }

  function emptyState(atlas, id, message) {
    const element = atlas.root.getElementById(id);
    if (!element) return;
    element.className = "";
    element.innerHTML = `<p class="no-data">${message}</p>`;
  }

  global.AtlasCharts = Object.freeze({ renderCharts, strategyMap, chart, emptyState });
})(globalThis);
