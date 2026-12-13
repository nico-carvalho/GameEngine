"""
CLI tool: Launch the browser-based game UI.

Usage:
    python -m cli.serve_ui --host 127.0.0.1 --port 8000

Starts a FastAPI/Uvicorn server that serves the common game shell plus
the per-game renderers registered in :mod:`interface.registry`. Open
the printed URL in a web browser to play.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

MIN_PYTHON = (3, 11)


def require_supported_python(version_info: Sequence[int] | None = None) -> None:
    """Fail before importing the web stack when the interpreter is unsupported."""
    current = sys.version_info if version_info is None else version_info
    if tuple(current[:2]) < MIN_PYTHON:
        version = ".".join(str(part) for part in current[:3])
        raise SystemExit(
            f"Game Engine requires Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer; "
            f"current interpreter is Python {version}. Create a project environment "
            "with `conda create -n game-engine python=3.12`."
        )


def main() -> None:
    require_supported_python()
    parser = argparse.ArgumentParser(
        description="Serve the Game Engine web UI.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Auto-reload on source changes (dev only)",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
    )
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - runtime dep check
        raise SystemExit(
            "uvicorn is required for cli.serve_ui. Install with `pip install uvicorn fastapi`."
        ) from exc

    url = f"http://{args.host}:{args.port}"
    print(f"Starting Game Engine UI at {url}")
    uvicorn.run(
        "interface.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
