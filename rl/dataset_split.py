"""Keep identical and reflection-equivalent positions in one data partition."""

from __future__ import annotations

import hashlib
import json
import struct

from rl.search_data import SearchDataExample

PARTITION_SCHEMA = "model_inputs.v4"


def position_key(example: SearchDataExample) -> str:
    observation = [
        struct.unpack("f", struct.pack("f", float(value)))[0] or 0.0
        for value in example.observation
    ]
    game = example.game.lower().replace(" ", "_")
    if game in {"4_in_a_row", "four_in_a_row"} and len(observation) in (126, 130):
        # Match the two CNN planes exactly: empty channels and trailing raw
        # observation metadata are not model inputs. Group mirrors before augmentation.
        planes = [
            observation[(row * 7 + col) * 3 + channel]
            for channel in (1, 2)
            for row in range(6)
            for col in range(7)
        ]
        reflected = [
            observation[(row * 7 + col) * 3 + channel]
            for channel in (1, 2)
            for row in range(6)
            for col in reversed(range(7))
        ]
        observation = min(planes, reflected)
        game = "four_in_a_row"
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
