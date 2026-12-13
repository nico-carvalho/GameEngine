"""Export candidate Git files without staging or copying ignored runtime data."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def export_source(root: Path, output: Path) -> list[dict[str, str | int]]:
    root = root.resolve()
    output = output.resolve()
    scratch = root / ".codex_tmp"
    if not output.is_relative_to(scratch) or output == scratch:
        raise ValueError("Export output must be a new directory under .codex_tmp")
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing export: {output}")
    git_root = Path(
        subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=root)
        .decode("utf-8")
        .strip()
    ).resolve()
    if git_root != root:
        raise ValueError("Run this tool from its original Git checkout, not from an export")
    paths = (
        subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root
        )
        .decode("utf-8")
        .split("\0")
    )
    manifest: list[dict[str, str | int]] = []
    sources = []
    for name in sorted(set(paths) - {""}):
        source = root / name
        if not source.exists():
            continue  # Tracked deletions are intentionally absent from the candidate.
        if source.is_symlink() or not source.resolve().is_relative_to(root):
            raise ValueError(f"Export source must be an owned regular file: {name}")
        if not source.is_file():
            raise ValueError(f"Export source is not a regular file: {name}")
        sources.append((name, source))
    if not sources:
        raise ValueError("No candidate source files found")
    output.mkdir(parents=True)
    for name, source in sources:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest.append(
            {
                "path": name,
                "bytes": source.stat().st_size,
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        )
    (output.parent / f"{output.name}-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".codex_tmp/source-export"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = export_source(root, args.output)
    print(f"Exported {len(manifest)} files to {args.output.resolve()}")
    print(f"Total bytes: {sum(int(item['bytes']) for item in manifest):,}")


if __name__ == "__main__":
    main()
