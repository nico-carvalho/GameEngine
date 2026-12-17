from __future__ import annotations

import json
from pathlib import Path

from interface.server import app as interface_app
from strategy.runner import StrategyRunner
from strategy.service import StrategyCatalog
from strategy.types import StrategyExperimentSpec


def test_catalog_hides_stale_forced_move_search_without_rewriting_artifact(monkeypatch):
    from strategy.types import artifact_versions

    stale = {"principal_variation": [["PLACE", 0, 1, 0]], "action_scores": []}
    stored = {
        "player_id": 0,
        "legal_count": 1,
        "position_key": "forced",
        "action_json": '["SELECT",3]',
        "legal_actions_json": '[["SELECT",3]]',
        "post_state_features_json": "{}",
        "search_json": json.dumps(stale),
    }

    class Store:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def run_payload(self):
            return {
                "spec": {"game_key": "kingdomino"},
                "provenance": {"artifact_versions": artifact_versions("kingdomino")},
            }

        def rows(self, query, params):
            if query.startswith("SELECT * FROM matches"):
                return [{"model_by_seat_json": '{"0":"heuristic"}', "profile": "tournament"}]
            if query.startswith("SELECT * FROM decisions"):
                return [dict(stored)]
            return []

    monkeypatch.setattr("strategy.service.StrategyStore", lambda path: Store())
    catalog = StrategyCatalog()
    monkeypatch.setattr(catalog, "_path", lambda run_id: Path("fixture.sqlite"))
    decision = catalog.get_match("run", "match")["decisions"][0]
    assert "principal_variation" not in decision["search"]
    assert "stale" in decision["search"]["unavailable_reason"]
    assert json.loads(stored["search_json"]) == stale


def test_alias_only_actions_preserve_local_regret_without_pooling(monkeypatch):
    from strategy.types import artifact_versions

    class Store:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def run_payload(self):
            return {
                "spec": {"game_key": "four_in_a_row"},
                "provenance": {
                    "artifact_versions": artifact_versions("four_in_a_row"),
                    "evidence_policy": {"profile_aliases": {"interactive": "tournament"}},
                },
            }

        def rows(self, query, params):
            if query.startswith("SELECT * FROM matches"):
                return [
                    {"model_by_seat_json": '{"0":"mcts_trunc_8_fast"}', "profile": "interactive"}
                ]
            if query.startswith("SELECT * FROM decisions"):
                return [
                    dict(
                        player_id=0,
                        legal_count=3,
                        position_key="root",
                        action_json="0",
                        legal_actions_json="[0,1,2]",
                        post_state_features_json="{}",
                        search_json="{}",
                    )
                ]
            if not query.startswith("WITH target_positions"):
                return []
            return [
                dict(
                    position_key="root",
                    player_id=0,
                    action_json=str(action),
                    model_by_seat_json='{"0":"mcts_trunc_8_fast"}',
                    profile=profile,
                    rewards_json=json.dumps({"0": value}),
                )
                for profile, action, value in [
                    ("tournament", 0, 0),
                    ("interactive", 0, 1),
                    ("legacy_batch", 1, 0.5),
                    ("interactive", 2, 0),
                ]
            ]

    monkeypatch.setattr("strategy.service.StrategyStore", lambda path: Store())
    catalog = StrategyCatalog()
    monkeypatch.setattr(catalog, "_path", lambda run_id: Path("fixture.sqlite"))
    decision = catalog.get_match("run", "match")["decisions"][0]
    estimates = {entry["action"]: entry for entry in decision["continuation_estimates"]}
    assert estimates[0]["visits"] == 1 and estimates[0]["avg_reward"] == 0
    assert estimates[0]["model_avg_reward"] == 1
    assert estimates[2]["visits"] == 0 and estimates[2]["avg_reward"] is None
    assert estimates[2]["model_visits"] == 1
    assert decision["empirical_regret"] == 0
    assert decision["pooled_empirical_regret"] == 0.5


def test_strategy_routes_are_registered(tmp_path: Path):
    del tmp_path
    paths = {route.path for route in interface_app.routes}
    assert "/analysis" in paths
    assert "/api/strategy/runs" in paths
    assert "/api/strategy/runs/{run_id}" in paths
    assert "/api/strategy/compare" in paths


def test_catalog_compares_multiple_immutable_runs(tmp_path: Path):
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("random",),
        games_per_configuration=1,
        interventions=False,
    )
    StrategyRunner(spec, output_dir=tmp_path, run_id="first").run()
    StrategyRunner(spec, output_dir=tmp_path, run_id="second").run()
    comparison = StrategyCatalog(tmp_path).compare_runs(["first", "second", "first"])
    assert comparison["run_ids"] == ["first", "second"]
    assert comparison["game_key"] == "four_in_a_row"
    assert {row["run_id"] for row in comparison["initiative"]} == {"first", "second"}
    assert all(run["integrity"]["verified"] for run in comparison["runs"])
