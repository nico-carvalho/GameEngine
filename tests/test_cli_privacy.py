"""Exercise human prompts and verbose/final output through the real CLI."""

import sys

import pytest

from cli import play_game
from engine.environment import Environment
from games.registry import make_game


@pytest.mark.parametrize("key", ["schotten_totten", "odin", "solitaire"])
def test_cli_human_output_never_uses_omniscient_renderer(monkeypatch, capsys, key):
    game = make_game(key, seed=19)
    observations = []
    hidden_snapshots = []
    observe = game.observation_string

    def observation(state, player):
        text = observe(state, player)
        observations.append((player, text))
        if key == "solitaire":
            hidden = {
                entry.card.label for col in state.tableau for entry in col if not entry.face_up
            }
        elif key == "odin":
            from games.odin.cards import card_str

            hidden = {card_str(card) for card in state.hands[1]}
        else:
            hidden = {repr(card) for card in state.hands[1]}
        hidden_snapshots.append(hidden)
        return text

    def full_state(*args, **kwargs):
        # Solitaire's observation renderer explicitly opts out of hidden cards.
        if key == "solitaire" and kwargs.get("reveal_hidden") is False:
            return original_render(*args, **kwargs)
        raise AssertionError("CLI exposed full hidden state")

    original_render = game.render_state
    monkeypatch.setattr(game, "render_state", full_state)
    monkeypatch.setattr(game, "observation_string", observation)
    monkeypatch.setattr(play_game, "make_game", lambda *args, **kwargs: game)
    monkeypatch.setattr(
        play_game,
        "Environment",
        lambda *args, **kwargs: Environment(
            *args, **kwargs, max_turns=2, strict=False, log_aborts=False
        ),
    )
    monkeypatch.setattr("builtins.input", lambda _: "0")
    players = ["human"] if key == "solitaire" else ["human", "random"]
    monkeypatch.setattr(sys, "argv", ["play", "--game", key, "--players", *players, "--seed", "19"])
    play_game.main()
    output = capsys.readouterr().out
    assert observations and all(player == 0 for player, _ in observations)
    assert observations[0][1] in output
    assert "Legal actions:" in output and "reward=" in output
    authorized = "\n".join(text for _, text in observations)
    sentinels = {card for card in set.intersection(*hidden_snapshots) if card not in authorized}
    assert sentinels, "fixture must retain at least one unseen sentinel card"
    assert all(card not in output for card in sentinels)


def test_local_human_prompts_follow_the_acting_seat(monkeypatch, capsys):
    from agents.human_agent import HumanAgent

    game = make_game("odin", seed=19)
    state = game.initial_state()
    monkeypatch.setattr("builtins.input", lambda _: "0")
    agent = HumanAgent()
    for seat in (0, 1):
        state.current_player = seat
        action = agent.select_action(game, state)
        output = capsys.readouterr().out
        assert game.observation_string(state, seat) in output
        assert action in game.legal_actions(state)
