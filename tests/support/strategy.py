"""Open a fresh Atlas store for tests."""

from pathlib import Path

from strategy.store import StrategyStore
from strategy.types import StrategyExperimentSpec


def _new_store(path: Path, spec: StrategyExperimentSpec) -> StrategyStore:
    store = StrategyStore(path, create=True)
    store.begin_run("test-run", spec, {"git_revision": "test"})
    return store
