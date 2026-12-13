"""Master seed resolution and compatibility for seeded match factories."""

from __future__ import annotations

import hashlib
import inspect
import secrets
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


def derive_seed(master_seed: int, stream: str) -> int:
    """Derive a stable independent stream; callers version their stream names."""
    digest = hashlib.sha256(f"{master_seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def resolve_seed(seed: int | None) -> int:
    """Choose an omitted master seed once so the recorded run can be replayed."""
    return secrets.randbits(32) if seed is None else seed


def call_seeded_factory(factory: Callable[..., T], seed: int | None) -> T:
    """Call a seed-aware or legacy zero-argument factory without hiding errors.

    Bind before calling: a TypeError raised inside a factory must propagate,
    rather than retrying construction and silently dropping the seed.
    """
    signature = inspect.signature(factory)
    try:
        signature.bind(seed=seed)
    except TypeError:
        try:
            signature.bind()
        except TypeError:
            signature.bind(seed)
            return factory(seed)
        return factory()
    return factory(seed=seed)
