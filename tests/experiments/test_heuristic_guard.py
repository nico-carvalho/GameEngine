"""Regression coverage from tests/test_packet_review_regressions.py at 11ff0c4."""

from agents.defaults import make_heuristic
from experiments.heuristic_promotion import _heuristic_factory
from games.four_in_a_row.evaluation import DEFAULT_WEIGHTS
from games.four_in_a_row.game import FourInARowGame


def test_scored_multiplayer_policy_uses_deployed_guard():
    game = FourInARowGame()
    state = game.initial_state()
    for col in [0, 6, 1, 6, 5, 6]:
        game.apply_action(state, col)
    weights = {k: v if k == "scale" else 0 for k, v in DEFAULT_WEIGHTS.items()}
    scored = _heuristic_factory(weights, "candidate")(game, 19)
    deployed = make_heuristic(game=game, weights=weights)
    assert scored.select_action(game, state) == deployed.select_action(game, state) == 6
