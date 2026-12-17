from __future__ import annotations

import json
from pathlib import Path

import pytest

from strategy.analysis import analyze_store
from strategy.replay import replay_match
from strategy.runner import StrategyRunner
from strategy.service import StrategyCatalog
from strategy.store import StrategyStore
from strategy.types import StrategyExperimentSpec


@pytest.mark.slow
def test_tiny_runner_builds_all_four_map_views_and_provenance(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=2,
        metadata={"intervention_blocks": 2},
    )
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="tiny")
    payload = runner.run()

    assert payload["summary"]["observational_matches"] == 2
    assert payload["summary"]["intervention_matches"] > 0
    assert set(payload["maps"]) == {
        "observed",
        "standardized",
        "causal",
        "causal_standardized",
        "difference",
    }
    assert payload["maps"]["observed"]
    assert payload["maps"]["causal"]
    causal_by_key = {
        (row["player_count"], row["model"], row["map_bin"]): row
        for row in payload["maps"]["causal"]
    }
    for standardized in payload["maps"]["causal_standardized"]:
        model = next(iter(standardized["models"]))
        source = causal_by_key[(standardized["player_count"], model, standardized["map_bin"])]
        assert standardized["ci_low"] == source["ci_low"]
        assert standardized["ci_high"] == source["ci_high"]
    assert payload["bias"]["distributions"]
    assert payload["claims"]
    assert payload["feature_schema"]
    assert payload["outcome_schema"]["primary"]["key"] == "win_share"
    assert payload["bias"]["score"] is None
    assert payload["bias"]["available"] is False
    summary_text = (tmp_path / "tiny" / "summary.md").read_text(encoding="utf-8")
    assert "**Bottom line:**" in summary_text
    assert "percentage points" in summary_text
    assert "paired seed/deal blocks" in summary_text
    assert "does not establish a general strategy recommendation" in summary_text
    assert all("top_rank_rate" in row for row in payload["maps"]["observed"])
    assert payload["run"]["status"] == "complete"
    json.loads((tmp_path / "tiny" / "manifest.json").read_text(encoding="utf-8"))
    assert json.loads((tmp_path / "tiny" / "integrity.json").read_text(encoding="utf-8"))[
        "run_sqlite_sha256"
    ]

    with StrategyStore(tmp_path / "tiny" / "run.sqlite") as store:
        rebuilt = analyze_store(store)
        matches = store.rows("SELECT match_id FROM matches")
        sections = {row["section"] for row in store.rows("SELECT section FROM aggregates")}
        assert {
            "summary",
            "outcome_schema",
            "outcomes",
            "executive_summary",
            "feature_schema",
            "maps",
            "bias",
            "claims",
        }.issubset(sections)
        assert all(replay_match(store, row["match_id"]).verified for row in matches)
    assert rebuilt["summary"] == payload["summary"]
    catalog_payload = StrategyCatalog(tmp_path).get_run("tiny")
    assert catalog_payload["integrity"]["verified"] is True
    verification = StrategyCatalog(tmp_path).verify_run("tiny")
    assert verification["verified"] is True
    assert verification["replayed_matches"] == verification["total_matches"]


def test_runner_compares_budget_profiles_without_false_robust_claim(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=1,
        comparison_profiles=("interactive",),
        interventions=False,
        metadata={"intervention_blocks": 1},
    )
    payload = StrategyRunner(spec, output_dir=tmp_path, run_id="budgets").run()
    assert payload["summary"]["profiles"] == ["interactive", "tournament"]
    assert payload["summary"]["matches"] == 2
    assert all(claim["status"] != "robust" for claim in payload["claims"])
    assert payload["summary"]["excluded_alias_matches"] == 1
    assert payload["summary"]["effective_profiles"] == ["tournament"]
    assert "1 budget profile." in payload["executive_summary"]["scope"]
    with StrategyStore(tmp_path / "budgets" / "run.sqlite") as store:
        rows = store.rows("SELECT match_id,profile FROM matches")
    catalog = StrategyCatalog(tmp_path)
    for row in rows:
        detail = catalog.get_match("budgets", row["match_id"])
        assert detail["match"]["profile"] == row["profile"]
        estimates = detail["decisions"][0]["continuation_estimates"]
        assert sum(entry["visits"] for entry in estimates) == 1
        assert sum(entry["model_visits"] for entry in estimates) == 1


def test_interrupted_run_resumes_without_repeating_completed_matches(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=2,
        interventions=False,
    )
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="resume")
    first = runner.run()
    with StrategyStore(tmp_path / "resume" / "run.sqlite") as store:
        match_ids = [row["match_id"] for row in store.rows("SELECT match_id FROM matches")]
        store.set_run_status("resume", "failed")

    resumed = runner.run(resume=True)
    with StrategyStore(tmp_path / "resume" / "run.sqlite") as store:
        resumed_ids = [row["match_id"] for row in store.rows("SELECT match_id FROM matches")]
    assert resumed["summary"] == first["summary"]
    assert resumed_ids == match_ids


def test_completed_strategy_artifact_cannot_be_resumed(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=1,
        interventions=False,
    )
    runner = StrategyRunner(spec, output_dir=tmp_path, run_id="immutable")
    runner.run()
    with pytest.raises(ValueError, match="immutable"):
        runner.run(resume=True)


def test_seeded_runs_are_reproducible_across_artifact_ids(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=2,
        interventions=False,
    )
    first = StrategyRunner(spec, output_dir=tmp_path, run_id="repro-a").run()
    second = StrategyRunner(spec, output_dir=tmp_path, run_id="repro-b").run()
    for section in (
        "summary",
        "initiative",
        "maps",
        "strategy_families",
        "bias",
        "claims",
    ):
        assert first[section] == second[section]
