"""Smoke tests for :mod:`engine.logging` (REFACTOR.md §10 - logging).

These nail down two invariants:

1. ``get_logger`` returns a logger under the ``odin`` namespace so CLIs
   can toggle the whole framework verbosity with one call.
2. ``configure_logging`` is idempotent — back-to-back calls do not
   accumulate duplicate handlers (so test suites that invoke several
   CLIs in sequence stay quiet).
"""

from __future__ import annotations

import io
import logging

from engine.logging import ROOT_NAMESPACE, configure_logging, get_logger


def test_get_logger_namespaces_under_odin() -> None:
    lg = get_logger("engine.environment")
    assert lg.name == "odin.engine.environment"
    lg_root = get_logger(ROOT_NAMESPACE)
    assert lg_root.name == ROOT_NAMESPACE


def test_configure_logging_is_idempotent() -> None:
    """Repeated ``configure_logging`` calls don't accumulate handlers."""
    framework = logging.getLogger(ROOT_NAMESPACE)
    for _ in range(3):
        configure_logging()
    assert len(framework.handlers) == 1


def test_configure_logging_emits_records() -> None:
    stream = io.StringIO()
    configure_logging(stream=stream)
    get_logger("tests.smoke").info("hello")
    text = stream.getvalue()
    assert "hello" in text
    assert "tests.smoke" in text
    assert "INFO" in text


def test_configure_logging_quiet_suppresses_info() -> None:
    stream = io.StringIO()
    configure_logging(quiet=True, stream=stream)
    get_logger("tests.smoke").info("should-not-appear")
    get_logger("tests.smoke").warning("should-appear")
    text = stream.getvalue()
    assert "should-not-appear" not in text
    assert "should-appear" in text
