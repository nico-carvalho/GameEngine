"""Minimal logging shim for the Odin Game AI framework.

Before this module, every subsystem that wanted to emit progress /
diagnostic output reached for ``print(...)``. That's fine for a CLI
smoke-test but hostile to every other consumer:

* Tests can't capture library output with ``caplog``.
* The web shell can't filter / redirect framework messages.
* ``pytest -s`` noise drowns the actually-failing assertion.
* There's no ``--verbose`` / ``--quiet`` knob; verbosity is baked in.

This module standardises the library side: every non-CLI module uses
:func:`get_logger` to obtain a ``logging.Logger`` namespaced to its
module path. CLIs call :func:`configure_logging` once at the top of
``main()`` and all library messages flow through the configured handler.

Design notes
------------

* **Library code never configures logging.** Only :func:`configure_logging`
  attaches handlers; library modules just emit records. Re-calling
  ``configure_logging`` is safe (removes prior handlers on the root).
* **User-facing CLI output stays on ``print``.** End-of-tournament
  tables, GA best-individual banners, and similar deliverables are the
  command's *output*, not its *log*. Only progress / diagnostic /
  warning output moves to ``logging``.
* **Format is intentionally terse** (``LEVEL name: msg``). No ISO
  timestamps by default — tournament logs would become unreadable. The
  ``include_time`` knob flips on a timestamp format for long-running
  training jobs (``cli/train_rl.py``).
"""

from __future__ import annotations

import logging
import sys
from typing import IO, Optional

#: Framework root logger namespace. All :func:`get_logger` calls
#: return descendants of this logger, so CLIs can set a single level
#: for the whole framework with ``logging.getLogger("odin").setLevel(...)``.
ROOT_NAMESPACE = "odin"

_DEFAULT_FORMAT = "%(levelname)s %(name)s: %(message)s"
_VERBOSE_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the framework namespace.

    ``name`` is typically the caller's ``__name__`` (e.g.
    ``"engine.environment"``). We prepend :data:`ROOT_NAMESPACE` so
    that CLIs can toggle the *whole* framework verbosity in one call.
    """
    if name.startswith(ROOT_NAMESPACE + "."):
        return logging.getLogger(name)
    if name == ROOT_NAMESPACE:
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_NAMESPACE}.{name}")


def configure_logging(
    verbose: bool = False,
    quiet: bool = False,
    include_time: bool = False,
    stream: Optional[IO[str]] = None,
) -> None:
    """Configure framework logging for a CLI entry point.

    Call this once at the top of ``main()``. Safe to call repeatedly —
    existing handlers on the framework logger are removed first, so
    tests that invoke several CLIs in sequence don't accumulate
    duplicate records.

    Args:
        verbose: Set framework level to ``DEBUG``. Overrides ``quiet``.
        quiet: Set framework level to ``WARNING``. Mutually exclusive
            with ``verbose`` (verbose wins).
        include_time: Prepend an ISO timestamp to each record.
        stream: Output stream (default ``sys.stderr``). Tests may pass
            ``io.StringIO`` to capture output without monkeypatching.
    """
    if verbose:
        level = logging.DEBUG
    elif quiet:
        level = logging.WARNING
    else:
        level = logging.INFO

    framework = logging.getLogger(ROOT_NAMESPACE)
    for handler in list(framework.handlers):
        framework.removeHandler(handler)

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(
        logging.Formatter(_VERBOSE_FORMAT if include_time else _DEFAULT_FORMAT)
    )
    framework.addHandler(handler)
    framework.setLevel(level)
    # Don't propagate to root: prevents the same record appearing twice
    # when the host process (e.g. a Jupyter kernel) has its own root
    # handler configured.
    framework.propagate = False


__all__ = ["get_logger", "configure_logging", "ROOT_NAMESPACE"]
