"""Atomically publish completed Atlas artifacts and seal the database."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from strategy.store import StrategyStore


def _atomic_export(path: Path, text: str) -> None:
    import tempfile

    fd, filename = tempfile.mkstemp(dir=path.parent)
    temp = Path(filename)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def publish_run(store: StrategyStore, analysis: dict[str, Any], run_id: str) -> None:
    """Commit completion only once the final page image has a durable recovery seal."""
    marker = store.path.parent / ".publishing"
    db = store.connection
    with db:
        store.complete_publication(run_id)
        digest = store.snapshot_hash()
        if marker.exists():
            if marker.read_text() != digest:
                raise ValueError("publication snapshot differs from pending database")
        else:
            try:
                _atomic_export(marker, digest)
            except OSError:
                # A failed acknowledgement after the atomic rename still left a valid seal.
                if marker.exists() and marker.read_text() == digest:
                    db.commit()
                raise
    analysis["run"] = store.run_payload()
    write_run_artifacts(store.path, analysis, run_id)


def write_run_artifacts(store_path: str | Path, analysis: dict[str, Any], run_id: str) -> None:
    path = Path(store_path)
    root = path.parent
    _atomic_export(root / "analysis.json", json.dumps(analysis, indent=2))
    _atomic_export(root / "summary.md", _render_executive_summary(analysis))
    files = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("manifest.json", "analysis.json", "summary.md")
    }
    files["run.sqlite"] = (root / ".publishing").read_text()
    _atomic_export(
        root / "integrity.json",
        json.dumps(
            {"run_id": run_id, "run_sqlite_sha256": files["run.sqlite"], "files": files}, indent=2
        ),
    )
    (root / ".publishing").unlink(missing_ok=True)


def _render_executive_summary(analysis: dict[str, Any]) -> str:
    report = analysis["executive_summary"]
    outcome = report["primary_outcome"]
    lines = [
        f"# {report['title']}",
        "",
        f"**Evidence status:** {report['readiness']}",
        "",
        (
            "**Bottom line:** At least one claim passed all confirmation checks."
            if report["readiness"] == "confirmatory"
            else "**Bottom line:** This run can generate hypotheses, but it does not establish "
            "a general strategy recommendation."
        ),
        "",
        "## What was run",
        "",
        report["scope"],
        "",
        "## What the numbers mean",
        "",
        f"Primary outcome: **{outcome['label']}**. {outcome['interpretation']}",
        "",
        "A difference of +10 percentage points means, for example, moving from 40% to 50% "
        "average win share. Forced-opening effects compare one opening with the average of "
        "the other openings under the same seed, deal, lineup, and continuation policy.",
        "",
        "Confidence intervals measure variation across the tested seed/deal blocks. They do "
        "not remove policy bias or prove that the result applies to stronger agents.",
        "",
        "## Seat / initiative",
        "",
    ]
    for finding in report["initiative_findings"]:
        evidence = (
            "paired observational comparison; seats were not randomly assigned"
            if finding["evidence_kind"] == "paired_observed"
            else finding["evidence_kind"].replace("_", " ")
        )
        lines.append(
            f"- {finding['player_count']} players: {finding['statement']} "
            f"(estimated difference {_signed_percent(finding['estimate'])}; 95% CI "
            f"[{_signed_percent(finding['ci_low'])}, "
            f"{_signed_percent(finding['ci_high'])}]; "
            f"n={finding['sample_size']} player outcomes; {evidence})."
        )
    if not report["initiative_findings"]:
        lines.append("- No seat estimate was available.")

    lines.extend(["", "## Forced-opening comparisons", ""])
    for finding in report["opening_findings"]:
        treated = finding.get("treatment_avg_win_share")
        control = finding.get("control_avg_win_share")
        absolute = (
            f" Treated win share: {_percent(treated)}; comparison win share: {_percent(control)}."
            if treated is not None and control is not None
            else ""
        )
        lines.append(
            f"- {finding['player_count']} players - {finding['treatment_label']}: "
            f"{_signed_percent(finding['estimate'])} versus the other openings "
            f"(95% CI [{_signed_percent(finding['ci_low'])}, "
            f"{_signed_percent(finding['ci_high'])}]; "
            f"n={finding['sample_size']} paired seed/deal blocks).{absolute} "
            f"Interpretation: {_plain_status(finding['status'])}"
        )
    if not report["opening_findings"]:
        lines.append("- No paired opening estimate was available.")

    lines.extend(["", "## Model-bias check", ""])
    if report["model_bias"]["available"]:
        lines.append(f"- Bias score: {report['model_bias']['score']:.3f}.")
    else:
        lines.append(f"- Not available: {report['model_bias']['reason']}")

    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {limitation}" for limitation in report["limitations"])
    if not report["limitations"]:
        lines.append("- No automatic limitation was triggered.")
    lines.extend(["", "## Recommended next step", "", report["next_action"], ""])
    return "\n".join(lines)


def _percent(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _signed_percent(value: float | None) -> str:
    if value is None:
        return "not estimable"
    return f"{100.0 * value:+.1f} percentage points"


def _plain_status(status: str) -> str:
    return {
        "robust": "confirmatory under the configured checks.",
        "model_sensitive": "model-sensitive; tested policies disagree.",
        "evidence_conflict": (
            "conflicting evidence; observational and forced-opening estimates point "
            "in different directions."
        ),
        "correlational": "correlational only; no forced-opening comparison.",
        "rejected": "not supported by the configured checks.",
        "exploratory": "exploratory; it has not been replicated across policies and budgets.",
    }.get(status, f"{status.replace('_', ' ')}.")
