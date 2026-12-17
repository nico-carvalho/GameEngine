"""Seeded game cases shared across registry-driven tests."""

from games.registry import get_game_keys, get_game_spec


def game_cases():
    cases = []
    for key in get_game_keys():
        spec = get_game_spec(key)
        # Keep the original short Odin matches and parameter IDs.
        options = {"point_limit": 10} if key == "odin" else {}
        cases.append((key, spec.instantiate, {"seed": 42, "extra": options}, spec.default_players))
    return cases
