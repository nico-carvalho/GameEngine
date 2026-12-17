"""Regression coverage from tests/test_cleanup.py at 11ff0c4."""

from __future__ import annotations

import pytest

from engine.seeds import call_seeded_factory


def test_factory_compatibility_does_not_hide_constructor_typeerror():
    assert call_seeded_factory(lambda: "legacy", 4) == "legacy"
    assert call_seeded_factory(lambda name="old": name, 4) == "old"
    assert call_seeded_factory(lambda value: value, 4) == 4
    assert call_seeded_factory(lambda *, seed: seed, 4) == 4
    calls = []

    def broken(seed=None):
        calls.append(seed)
        raise TypeError("constructor failed")

    with pytest.raises(TypeError, match="constructor failed"):
        call_seeded_factory(broken, 4)
    assert calls == [4]
