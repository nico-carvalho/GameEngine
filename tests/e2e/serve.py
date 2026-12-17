"""Run one isolated application per Playwright worker until its stdin closes."""

from __future__ import annotations

import asyncio
import socket
import sys
import tempfile
from contextlib import chdir
from pathlib import Path

import uvicorn

from interface.server import create_app
from strategy.runner import StrategyRunner
from strategy.types import StrategyExperimentSpec


async def serve() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        config = uvicorn.Config(
            create_app(), log_level="warning", access_log=False, timeout_graceful_shutdown=3
        )
        server = uvicorn.Server(config)
        task = asyncio.create_task(server.serve(sockets=[sock]))
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("Server startup failed")
            await asyncio.sleep(0.01)
        print(f"http://127.0.0.1:{sock.getsockname()[1]}", flush=True)
        await asyncio.to_thread(sys.stdin.readline)
        server.should_exit = True
        await task


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory(prefix="game-engine-e2e-") as directory,
        chdir(Path(directory)),
    ):
        spec = StrategyExperimentSpec(
            "four_in_a_row",
            (2,),
            ("random", "heuristic"),
            games_per_configuration=2,
            seed=19,
            interventions=False,
        )
        StrategyRunner(spec, run_id="browser-19").run()
        with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
            runner.run(serve())
