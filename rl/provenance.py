"""Shared RL dataset provenance helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

PROVENANCE_SCHEMA = "search_dataset_provenance.v1"
PROMOTION_REQUIRED_FIELDS: dict[str, Any] = {
    "role": "validation",
    "dedupe": True,
    "hash_split": True,
    "held_out": True,
}


def provenance_path(path: str | Path) -> Path:
    return Path(f"{path}.provenance.json")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_dataset_provenance(path: str | Path, payload: dict[str, Any]) -> dict[str, Any]:
    out = provenance_path(path)
    data = dict(payload)
    data.setdefault("schema", PROVENANCE_SCHEMA)
    data["dataset_sha256"] = file_sha256(path)
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def load_dataset_provenance(
    dataset_path: str | Path,
    *,
    require: bool = False,
) -> tuple[dict[str, Any] | None, list[str]]:
    dataset = Path(dataset_path)
    sidecar = provenance_path(dataset)
    errors: list[str] = []
    if not sidecar.exists():
        if require:
            errors.append(f"missing provenance sidecar {sidecar}")
        return None, errors
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return None, [f"invalid provenance JSON: {exc}"]
    expected_sha = payload.get("dataset_sha256")
    actual_sha = file_sha256(dataset)
    if expected_sha != actual_sha:
        errors.append(
            "provenance dataset_sha256 does not match dataset: "
            f"expected {expected_sha!r}, got {actual_sha!r}"
        )
    if payload.get("schema") != PROVENANCE_SCHEMA:
        errors.append(f"unexpected provenance schema: {payload.get('schema')!r}")
    return payload, errors


def promotion_provenance_errors(
    provenance: dict[str, Any] | None,
) -> list[str]:
    if provenance is None:
        return []
    errors: list[str] = []
    for key, expected in PROMOTION_REQUIRED_FIELDS.items():
        if provenance.get(key) != expected:
            errors.append(
                f"promotion provenance requires {key}={expected!r}, "
                f"got {provenance.get(key)!r}"
            )
    try:
        output_examples = int(provenance.get("output_examples", 0))
    except (TypeError, ValueError):
        output_examples = 0
    if output_examples <= 0:
        errors.append("promotion provenance requires output_examples > 0")
    return errors


def load_promotion_provenance(
    dataset_path: str | Path,
    *,
    purpose: str,
) -> dict[str, Any]:
    provenance, errors = load_dataset_provenance(dataset_path, require=True)
    if provenance is None:
        if errors:
            raise ValueError(
                f"{purpose} requires valid dataset provenance: "
                + "; ".join(errors)
            )
        sidecar = provenance_path(dataset_path)
        raise ValueError(
            f"{purpose} requires dataset provenance sidecar {sidecar}. "
            "Rebuild validation data with cli.prepare_rl_dataset --dedupe --hash-split."
        )
    promotion_errors = promotion_provenance_errors(provenance)
    if errors or promotion_errors:
        details = "; ".join(errors + promotion_errors)
        if any("dataset_sha256" in error for error in errors):
            raise ValueError(
                f"{purpose} dataset hash does not match provenance sidecar: "
                f"{details}"
            )
        raise ValueError(f"{purpose} requires promotion-safe provenance: {details}")
    return provenance
