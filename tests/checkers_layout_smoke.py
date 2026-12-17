"""Measure actual Checkers squares with a local Chromium browser, without a server."""

import re
import subprocess
import sys
import tempfile
from pathlib import Path


def check_layout(browser: Path, interface: Path) -> None:
    shell = (interface / "templates/index.html").read_text(encoding="utf-8").split("<script")[0]
    static = interface / "static"

    def inline_style(match: re.Match[str]) -> str:
        return "<style>" + (static / match[1]).read_text(encoding="utf-8") + "</style>"

    shell = re.sub(r'<link rel="stylesheet" href="/static/([^"]+)">', inline_style, shell)
    renderer = (static / "renderers/checkers.js").read_text(encoding="utf-8")
    page = (
        shell
        + "<script>"
        + renderer
        + """
    const canvas = document.getElementById("game-canvas");
    canvas.classList.add("game-checkers");
    new CheckersRenderer(canvas).render({board: Array.from({length:10}, () => Array(10).fill(3))}, {});
    const cells = Array.from(canvas.querySelectorAll(".checkers-square"), s => s.getBoundingClientRect());
    const tracks = axis => new Set(cells.map(c => c[axis])).size;
    const valid = cells.length === 100 && tracks("x") === 10 && tracks("y") === 10
        && cells.every(c => c.width >= 24 && Math.abs(c.width - c.height) < 1
            && c.left >= 0 && c.right <= innerWidth);
    document.title = (valid ? "PASS" : "FAIL") + " " + innerWidth + " " + cells[0].width;
    </script></body></html>"""
    )
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        root = Path(directory)
        fixture = root / "layout.html"
        fixture.write_text(page, encoding="utf-8")
        for width in (1280, 390):
            result = subprocess.run(
                [
                    str(browser),
                    "--headless=new",
                    "--disable-gpu",
                    "--no-first-run",
                    "--disable-background-networking",
                    "--disable-sync",
                    "--no-proxy-server",
                    "--host-resolver-rules=MAP * ~NOTFOUND",
                    "--force-device-scale-factor=1",
                    f"--user-data-dir={root / 'profile'}",
                    f"--window-size={width},820",
                    "--dump-dom",
                    fixture.as_uri(),
                ],
                capture_output=True,
                timeout=60,
                check=True,
            )
            if sys.platform == "win32" and not result.stdout.strip():
                # Some Windows Edge builds exit successfully without piping --dump-dom.
                reader = Path(__file__).parent / "support" / "checkers_layout.cjs"
                title = subprocess.check_output(
                    ["node", str(reader), str(browser), fixture.as_uri(), str(width)],
                    text=True,
                    timeout=60,
                ).strip()
            else:
                match = re.search(rb"<title>(.*?)</title>", result.stdout)
                assert match, result.stderr[-500:]
                title = match[1].decode()
            print(title)
            assert title.startswith("PASS ")
            assert (int(title.split()[1]) <= 700) == (width <= 700)


if __name__ == "__main__":
    check_layout(Path(sys.argv[1]), Path(__file__).resolve().parents[1] / "interface")
