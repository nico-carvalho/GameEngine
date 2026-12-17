"""Shared RL dataset provenance helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    from engine.game import Game
    from rl.search_data import SearchDataExample

PROVENANCE_SCHEMA = "search_dataset_provenance.v1"
PROMOTION_REQUIRED_FIELDS: dict[str, Any] = {
    "role": "validation",
    "dedupe": True,
    "hash_split": True,
    "held_out": True,
    "partition_schema": "model_inputs.v4",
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
                f"promotion provenance requires {key}={expected!r}, got {provenance.get(key)!r}"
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
    return load_promotion_dataset(dataset_path, purpose=purpose)[0]


def load_promotion_dataset(
    dataset_path: str | Path, *, purpose: str
) -> tuple[dict[str, Any], list[SearchDataExample]]:
    """Return the same validation rows used to check the sidecar's bound split."""
    provenance, errors = load_dataset_provenance(dataset_path, require=True)
    if provenance is None:
        if errors:
            raise ValueError(f"{purpose} requires valid dataset provenance: " + "; ".join(errors))
        sidecar = provenance_path(dataset_path)
        raise ValueError(
            f"{purpose} requires dataset provenance sidecar {sidecar}. "
            "Rebuild validation data with cli.prepare_rl_dataset --dedupe --hash-split."
        )
    promotion_errors = promotion_provenance_errors(provenance)
    if errors or promotion_errors:
        details = "; ".join(errors + promotion_errors)
        if any("dataset_sha256" in error for error in errors):
            raise ValueError(f"{purpose} dataset hash does not match provenance sidecar: {details}")
        raise ValueError(f"{purpose} requires promotion-safe provenance: {details}")
    training_path = provenance.get("training_dataset")
    if not training_path or not Path(training_path).is_file():
        raise ValueError(f"{purpose} requires the training corpus bound to validation provenance")
    if file_sha256(training_path) != provenance.get("training_dataset_sha256"):
        raise ValueError(f"{purpose} training corpus changed since validation was prepared")
    from rl.dataset_split import require_disjoint
    from rl.search_data import read_search_data

    training = read_search_data(training_path)
    validation = read_search_data(dataset_path)
    require_disjoint(training, validation)
    if any(
        ex.game.casefold().replace(" ", "_") in {"four_in_a_row", "4_in_a_row"} for ex in validation
    ):
        from rl.dataset_split import position_key
        from rl.final_holdout import final_examples

        reserved = {position_key(ex) for ex in final_examples()}
        for name, rows in (("training", training), ("validation", validation)):
            overlap = reserved.intersection(position_key(ex) for ex in rows)
            if overlap:
                raise ValueError(f"{len(overlap)} {name} inputs overlap the frozen final holdout")
    return provenance, validation


def verified_position_groups(payload: dict[str, Any]) -> set[str] | None:
    """Check both recorded partition lists against their counts and saved hashes."""
    seen: set[str] = set()
    for part in ("training", "validation"):
        keys = payload.get(f"{part}_position_keys")
        if not isinstance(keys, list) or not all(
            isinstance(k, str) and len(k) == 64 and all(c in "0123456789abcdef" for c in k)
            for k in keys
        ):
            return None
        count = payload.get(f"{part}_group_count")
        if type(count) is not int or count != len(keys) or keys != sorted(set(keys)):
            return None
        if part == "training" and not keys:
            return None
        digest = hashlib.sha256(json.dumps(keys).encode()).hexdigest()
        if digest != payload.get(f"{part}_group_manifest") or seen.intersection(keys):
            return None
        seen.update(keys)
    return seen


class SchemaVersions(TypedDict):
    rules_version: int
    observation_version: int
    action_codec_version: int


class BoardIdentity(TypedDict, total=False):
    board_rules: dict[str, int]
    identity_version: int
    num_players: int
    rules_variant: str
    game_options: dict[str, int]


class LearningIdentity(SchemaVersions, BoardIdentity):
    game: str


def learning_schema(game_key: str, *, game: Game | None = None) -> LearningIdentity:
    """Use the producing instance. Keep the existing fixed learner schemas byte-compatible."""
    from games.registry import make_game, spec_for_game

    if game is None:
        game = make_game(game_key)
    spec = spec_for_game(game)
    if spec.key != game_key:
        raise ValueError(f"Wrong game or rules variant for {game_key}")
    versions: SchemaVersions = {
        "rules_version": getattr(game, "rules_version", 1),
        "observation_version": getattr(game, "observation_version", 1),
        "action_codec_version": getattr(game, "action_codec_version", 1),
    }
    identity: LearningIdentity = {"game": game_key, **versions}
    if hasattr(game, "board_rules"):
        identity["board_rules"] = dict(game.board_rules)
    elif spec.integer_options:
        identity["game_options"] = {name: getattr(game, name) for name in spec.integer_options}
    if spec.rules_variant is not None:
        identity["rules_variant"] = spec.rules_variant
    if spec.takes_num_players or "rules_variant" in identity or "game_options" in identity:
        identity["identity_version"] = 2
        identity["num_players"] = game.num_players
    return identity


def validate_learning_schema(
    metadata: Mapping[str, Any],
    game_key: str,
    *,
    allow_legacy: bool = False,
    game: Game | None = None,
) -> bool:
    """Return whether identity is verified; known 4IR legacy remains inspectable/playable."""
    expected: Mapping[str, object] = learning_schema(game_key, game=game)
    if not isinstance(metadata, dict) or metadata.get("game", game_key) != game_key:
        raise ValueError(f"Wrong game or invalid learning schema; expected {game_key}")
    for field in ("identity_version", "num_players", "rules_variant", "game_options"):
        if field in expected or field in metadata:
            actual = metadata.get(field)
            if (
                field not in expected
                or type(actual) is not type(expected[field])
                or actual != expected[field]
                or (isinstance(actual, dict) and any(type(v) is not int for v in actual.values()))
            ):
                raise ValueError(f"Unsupported learning schema for {game_key}: {field}")
    keys = ("rules_version", "observation_version", "action_codec_version")
    if "board_rules" in metadata and (
        not isinstance(metadata["board_rules"], dict)
        or any(type(v) is not int for v in metadata["board_rules"].values())
        or metadata["board_rules"] != expected.get("board_rules")
    ):
        raise ValueError(
            f"Unsupported training board rules for {game_key}: {metadata['board_rules']}"
        )
    # Legacy boards cannot establish compatibility with another target
    # length, even when both sets of rules use the same tensor shape.
    if (
        game_key == "four_in_a_row"
        and "board_rules" not in metadata
        and game is not None
        and expected["board_rules"] != learning_schema(game_key)["board_rules"]
    ):
        raise ValueError(f"Missing board_rules for nonstandard {game_key}")
    if not any(key in metadata for key in keys):
        if allow_legacy and game_key == "four_in_a_row":
            return False
        raise ValueError("Missing learning schema; regenerate data or retrain the checkpoint")
    if any(type(metadata.get(key)) is not int or metadata[key] != expected[key] for key in keys):
        raise ValueError(f"Unsupported learning schema for {game_key}; regenerate data or retrain")
    if "board_rules" in expected and "board_rules" not in metadata:
        if allow_legacy:
            return False
        raise ValueError(f"Missing board_rules for {game_key}")
    return True


def validate_learning_examples(
    examples: Iterable[SearchDataExample], game_key: str, *, game: Game | None = None
) -> bool:
    from games.registry import get_game_spec, make_game

    if game is None:
        game = make_game(game_key)

    names = {
        game_key.casefold(),
        get_game_spec(game_key).display_name.casefold(),
        game.name.casefold(),
    }
    verified = True
    identities = set()
    for example in examples:
        from rl.target_validation import validate_example

        validate_example(example)
        if example.game.casefold() not in names:
            raise ValueError(f"Wrong game in training data; expected {game_key}")
        current = validate_learning_schema(example.metadata, game_key, allow_legacy=True, game=game)
        if game_key == "four_in_a_row" and (
            "board_rules" not in example.metadata
            or len(example.observation)
            == 3 * example.metadata["board_rules"]["rows"] * example.metadata["board_rules"]["cols"]
        ):
            current = False
        identities.add(current)
        verified = verified and current
    if len(identities) > 1:
        raise ValueError(
            "Mixed legacy and versioned learning schemas; regenerate a consistent dataset"
        )
    return verified
