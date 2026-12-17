"""Exercise real arena matches without writing Elo or training artifacts."""

import sys
from functools import partial

import pytest

from agents.defaults import AgentRequest
from agents.determinization import wrap_if_imperfect
from agents.profiles import LEGACY_BATCH
from cli import play_game, run_tournament
from cli import run_arena as arena_cli
from experiments.arena import play_series
from experiments.parallel import GameFactory
from games.registry import get_game_keys, make_game
from rl.learn.alphazero.arena import ArenaConfig, run_arena


@pytest.mark.parametrize("key", get_game_keys())
def test_series_for_each_game(key):
    random = AgentRequest("random", "arena")
    solo = key.startswith("solitaire")
    # Deal 1 reaches repetition quickly in both Klondike variants.
    result = play_series(GameFactory(key), random, random, games=1, seed=1 if solo else 19)
    assert result.wins + result.draws + result.losses == result.clean_games == 1
    assert result.metadata["paired_solo"] == solo
    assert result.metadata["pimc_worlds"] == (4 if solo else 20)


def test_course_arena_seeds_deals_and_agents_with_actual_game():
    observations = []

    def factory(*, game, seed):
        observations.append((game.state_key(game.initial_state()), seed))
        return AgentRequest("random")(seed, game=game)

    def series():
        return run_arena(
            GameFactory("kingdomino"), factory, factory, config=ArenaConfig(games=2, seed=17)
        )

    assert series() == series()
    assert observations[:4] == observations[4:]
    assert observations[0][0] != observations[2][0]
    assert observations[0][1] != observations[1][1]


def test_constructor_failure_is_not_retried():
    calls = []

    def fail(seed=None):
        calls.append(seed)
        raise TypeError("internal failure")

    with pytest.raises(TypeError, match="internal failure"):
        play_series(GameFactory("checkers"), fail, AgentRequest("random"), games=1, seed=1)
    assert len(calls) == 1


def test_external_cap_continues_series_without_scoring(monkeypatch):
    from experiments import arena

    calls = []
    run = arena.run_match

    def observe(*args, **kwargs):
        calls.append(kwargs["chance_seed"])
        return run(*args, **kwargs)

    monkeypatch.setattr(arena, "run_match", observe)
    random = AgentRequest("random")
    result = play_series(
        GameFactory("four_in_a_row"), random, random, games=2, seed=19, max_turns=1
    )
    assert calls == [19, 20]
    assert result.games == 2 and result.clean_games == 0
    assert result.wins == result.losses == result.draws == 0


@pytest.mark.parametrize("override,expected", [(None, [1, 20, 20, 1]), (3, [3] * 4)])
def test_outer_worlds_follow_seat_rotation(monkeypatch, override, expected):
    from experiments import match_runner

    calls = []
    wrap = match_runner.wrap_if_imperfect

    def observe(*args, **kwargs):
        calls.append(kwargs["num_worlds"])
        return wrap(*args, **kwargs)

    monkeypatch.setattr(match_runner, "wrap_if_imperfect", observe)
    play_series(
        GameFactory("odin"),
        AgentRequest("random", profile=LEGACY_BATCH),
        AgentRequest("random"),
        games=2,
        max_turns=1,
        seed=19,
        pimc_worlds=override,
    )
    assert calls == expected


@pytest.mark.parametrize("key", ["solitaire", "solitaire_legacy"])
def test_legacy_solo_budget_is_one_world_for_both_deals(key):
    legacy = AgentRequest("random", profile=LEGACY_BATCH)
    result = play_series(GameFactory(key), legacy, legacy, seed=1, games=1)
    assert result.metadata["pimc_worlds"] == 1
    assert result.clean_games == 1


def test_partial_request_keeps_its_budget():
    legacy = partial(AgentRequest("random", "arena", LEGACY_BATCH))
    result = play_series(
        GameFactory("odin"), legacy, AgentRequest("random"), games=1, max_turns=1, seed=19
    )
    assert result.metadata["pimc_worlds"] == {"candidate": 1, "opponent": 20}


@pytest.mark.parametrize("cli", [arena_cli, run_tournament, play_game])
@pytest.mark.parametrize("interruption", [KeyboardInterrupt, EOFError])
def test_human_cancellation_skips_results_and_elo(cli, interruption, tmp_path, monkeypatch, capsys):
    def cancel(prompt):
        raise interruption

    monkeypatch.chdir(tmp_path)
    flag = "--players" if cli is play_game else "--agents"
    monkeypatch.setattr(sys, "argv", ["play", "--game", "four_in_a_row", flag, "Human", "random"])
    monkeypatch.setattr("builtins.input", cancel)
    cli.main()
    output = capsys.readouterr().out
    assert "Game cancelled." in output
    assert "Elo updated" not in output and "wins |" not in output
    assert not (tmp_path / "logs").exists()


def test_multiplayer_rotation(monkeypatch):
    from experiments import arena

    seats = []
    run = arena.run_match

    def observe(game, agents, **kw):
        assert len({id(a) for a in agents}) == 3
        seats.append([a.label for a in agents].index("candidate"))
        return run(game, agents, **kw)

    monkeypatch.setattr(arena, "run_match", observe)
    play_series(
        GameFactory("kingdomino", num_players=3),
        AgentRequest("random", label="candidate"),
        AgentRequest("random"),
        games=3,
        seed=19,
    )
    assert seats == [0, 1, 2]


def test_human_is_prompted_once_and_never_sent_to_worker(monkeypatch):
    agent = arena_cli._seat("human")()
    assert wrap_if_imperfect(agent, make_game("odin", seed=19)) is agent
    monkeypatch.setattr(
        sys, "argv", ["tournament", "--game", "odin", "--agents", "human", "random", "--parallel"]
    )
    with pytest.raises(SystemExit) as exc:
        run_tournament.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("cli", [arena_cli, run_tournament])
def test_play_against_a_real_agent_in_the_terminal(monkeypatch, tmp_path, cli, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "play",
            "--game",
            "four_in_a_row",
            "--agents",
            "human",
            "heuristic",
            "--games",
            "1",
            "--seed",
            "19",
        ],
    )
    monkeypatch.setattr("builtins.input", lambda prompt: "0")
    cli.main()
    log = capsys.readouterr().out
    assert "Legal actions:" in log
    assert ("1/1 clean" if cli is arena_cli else "Elo updated.") in log
    if cli is arena_cli:
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("key", ["solitaire", "solitaire_legacy"])
def test_capped_deals_cannot_produce_a_draw_or_promotion(key, monkeypatch):
    from games.solitaire.game import SolitaireGame

    monkeypatch.setattr(SolitaireGame, "max_game_length", property(lambda self: 1))
    random = AgentRequest("random", "arena")
    result = run_arena(
        GameFactory(key), random, random, config=ArenaConfig(games=1, seed=2, promotion_win_rate=0)
    )
    assert not result.promoted
    assert result.result.games == 1 and result.result.clean_games == 0
    assert result.result.wins == result.result.draws == result.result.losses == 0
