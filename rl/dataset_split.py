"""Keep identical and reflection-equivalent positions in one data partition."""

from __future__ import annotations

import hashlib
import json
import struct

from rl.provenance import LearningIdentity
from rl.search_data import SearchDataExample
from rl.target_validation import board_dimensions

PARTITION_SCHEMA = "model_inputs.v4"
DEDUPE_SCHEMA = "learning_identity.v1"


def dedupe_key(example: SearchDataExample) -> tuple[str, str]:
    """Keep distinct rules and codecs even when the learner sees the same input.

    Missing legacy fields remain missing. Seed, episode and teacher metadata
    do not define a game. The v4 partition still groups equal model inputs.
    """
    identity = {
        key: example.metadata[key]
        for key in LearningIdentity.__annotations__
        if key in example.metadata
    }
    return position_key(example), json.dumps(identity, sort_keys=True, separators=(",", ":"))


def position_key(example: SearchDataExample) -> str:
    observation = [
        struct.unpack("f", struct.pack("f", float(value)))[0] or 0.0
        for value in example.observation
    ]
    game = example.game.lower().replace(" ", "_")
    if game in {"4_in_a_row", "four_in_a_row"}:
        rows, cols, connect = board_dimensions(example)
        if len(observation) not in (rows * cols * 3, rows * cols * 3 + 4):
            raise ValueError("Invalid Four in a Row observation shape")
        # Match the two CNN planes exactly: empty channels and trailing raw
        # observation metadata are not model inputs. Group mirrors before augmentation.
        planes = [
            observation[(row * cols + col) * 3 + channel]
            for channel in (1, 2)
            for row in range(rows)
            for col in range(cols)
        ]
        reflected = [
            observation[(row * cols + col) * 3 + channel]
            for channel in (1, 2)
            for row in range(rows)
            for col in reversed(range(cols))
        ]
        observation = min(planes, reflected)
        game = "four_in_a_row"
        if (rows, cols, connect) != (6, 7, 4):
            game = f"{game}:{rows}x{cols}:connect{connect}"
    payload = [PARTITION_SCHEMA, game, observation]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def split_positions(
    examples: list[SearchDataExample],
    *,
    fraction: float,
    salt: str = "",
) -> tuple[list[SearchDataExample], list[SearchDataExample]]:
    if not 0.0 <= fraction < 1.0:
        raise ValueError("validation fraction must be in [0, 1)")
    keyed = [(position_key(ex), ex) for ex in examples]
    groups = {key for key, _ in keyed}
    if fraction == 0 or len(groups) < 2:
        return list(examples), []
    ranked = sorted(groups, key=lambda key: hashlib.sha256((salt + key).encode()).digest())
    threshold = fraction * 2**256
    held_out = {
        key
        for key in ranked
        if int.from_bytes(hashlib.sha256((salt + key).encode()).digest(), "big") < threshold
    }
    if not held_out:
        held_out.add(ranked[0])
    if len(held_out) == len(groups):
        held_out.remove(ranked[-1])
    return (
        [ex for key, ex in keyed if key not in held_out],
        [ex for key, ex in keyed if key in held_out],
    )


def require_disjoint(train: list[SearchDataExample], validation: list[SearchDataExample]) -> None:
    if {position_key(ex) for ex in train} & {position_key(ex) for ex in validation}:
        raise ValueError("Training and validation datasets overlap (including reflected positions)")
