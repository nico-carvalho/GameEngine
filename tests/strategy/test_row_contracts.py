"""SQLite JSON decoding preserves extensions but rejects incompatible column shapes."""

import json

import pytest

from strategy.analysis import _load_decisions, _load_matches
from strategy.contracts import AnalysisResult, Comparison, DecisionData, MatchData
from strategy.runner import StrategyRunner
from strategy.service import StrategyCatalog
from strategy.store import StrategyStore
from strategy.types import StrategyExperimentSpec


def test_sqlite_analysis_and_json_contracts(tmp_path):
    spec = StrategyExperimentSpec(
        "four_in_a_row", (2,), ("random",), games_per_configuration=1, interventions=False
    )
    doc = StrategyRunner(spec, output_dir=tmp_path, run_id="contract").run()
    assert AnalysisResult.__required_keys__ <= doc.keys()
    catalog = StrategyCatalog(tmp_path)
    comparison = catalog.compare_runs(["contract"])
    assert Comparison.__required_keys__ <= json.loads(json.dumps(comparison)).keys()
    # Corrupt only an in-memory copy, never the published database.
    with (
        StrategyStore(tmp_path / "contract" / "run.sqlite") as published,
        StrategyStore(":memory:", create=True) as store,
    ):
        published.connection.backup(store.connection)
        assert _load_matches(store)[0].keys() >= MatchData.__required_keys__
        assert _load_decisions(store)[0].keys() >= DecisionData.__required_keys__
        store.connection.execute("UPDATE decisions SET search_json='[]'")
        with pytest.raises(ValueError, match="search_json"):
            _load_decisions(store)
        store.connection.execute("UPDATE matches SET rewards_json='null'")
        with pytest.raises(ValueError, match="rewards_json"):
            _load_matches(store)
