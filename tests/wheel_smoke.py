"""Run outside the checkout with python -P so tests/games cannot shadow games."""

import asyncio
import json
import os
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from agents.defaults import TOURNAMENT, VALID_AGENT_KEYS, AgentRequest, load_tuned_heuristic_weights
from engine.config_registry import ConfigRegistry
from games.registry import get_game_keys, make_game
from interface.game_session import build_session
from interface.server import _STATIC_DIR, create_app


def main():
    assert (_STATIC_DIR / "app.js").is_file()
    assert (_STATIC_DIR / "atlas_api.js").is_file()
    assert (_STATIC_DIR / "atlas_charts.js").is_file()
    assert (_STATIC_DIR / "atlas_exports.js").is_file()
    assert (_STATIC_DIR / "analysis.js").is_file()
    for game in ("four_in_a_row", "schotten_totten", "kingdomino", "odin", "checkers", "solitaire"):
        assert (_STATIC_DIR / "renderers" / f"{game}.js").is_file()
    with TestClient(create_app()) as client:
        assert client.get("/").status_code == 200
        assert client.get("/analysis").status_code == 200
        for asset in _STATIC_DIR.rglob("*"):
            if asset.is_file():
                assert (
                    client.get("/static/" + asset.relative_to(_STATIC_DIR).as_posix()).status_code
                    == 200
                )
        for game in (
            "four_in_a_row",
            "schotten_totten",
            "kingdomino",
            "odin",
            "checkers",
            "solitaire",
            "solitaire_legacy",
        ):
            session = build_session(
                game, ["human"] * (1 if game.startswith("solitaire") else 2), seed=11
            )
            asyncio.run(session.advance_until_human())
            json.dumps(session.full_state_message(), allow_nan=False)
    for key in get_game_keys():
        instance = make_game(key, seed=11)
        for model in VALID_AGENT_KEYS:
            agent = AgentRequest(model, "tournament", TOURNAMENT)(11, game=instance)
            assert callable(agent.select_action)
    from dataclasses import asdict

    from rl.final_holdout import final_examples
    from rl.games.four_in_a_row.tactics import generate_tactical_search_examples
    from rl.registry import get_learner, learning_games

    assert set(learning_games("supervised")) == {"four_in_a_row", "schotten_totten"}
    with tempfile.TemporaryDirectory() as dataset_dir:
        dataset = Path(dataset_dir) / "sample.jsonl"
        example = generate_tactical_search_examples(count=1, seed=0)[0]
        dataset.write_text(json.dumps(asdict(example)), encoding="utf-8")
        assert len(get_learner("four_in_a_row").validate_data(dataset)) == 1

    assert len(final_examples()) == 32
    assert make_game("solitaire").rules_variant == "classic_klondike"
    assert make_game("solitaire_legacy").rules_variant == "legacy_any_rank"
    game = make_game("four_in_a_row")
    assert load_tuned_heuristic_weights(game)
    with tempfile.TemporaryDirectory() as directory:
        config = Path(directory) / "four_in_a_row" / "heuristic"
        config.mkdir(parents=True)
        (config / "latest.json").write_text("not JSON", encoding="utf-8")
        try:
            load_tuned_heuristic_weights(game, config_dir=directory)
        except json.JSONDecodeError:
            pass
        else:
            raise AssertionError("Invalid override silently fell back to bundled weights")
    with tempfile.TemporaryDirectory() as directory:
        previous = Path.cwd()
        try:
            os.chdir(directory)
            registry = ConfigRegistry()
            bundled = registry.load("four_in_a_row", "heuristic")
            override = bundled.to_dict()
            override["params"] = {"piece_center": 123.0}
            target = Path("configs/four_in_a_row/heuristic")
            target.mkdir(parents=True)
            (target / "latest.json").write_text(json.dumps(override), encoding="utf-8")
            assert load_tuned_heuristic_weights(game) == override["params"]
            assert (
                load_tuned_heuristic_weights(game, config_dir=str(Path("configs").resolve()))
                == override["params"]
            )
            try:
                load_tuned_heuristic_weights(game, config_dir=str(Path("missing").resolve()))
            except FileNotFoundError:
                pass
            else:
                raise AssertionError("Missing explicit configuration silently fell back")
        finally:
            os.chdir(previous)
    print(
        "Installed wheel: seven game keys, frozen holdout, UI routes/assets, bundled/local/custom weights, "
        "configuration precedence and invalid/missing overrides passed"
    )


if __name__ == "__main__":
    main()
