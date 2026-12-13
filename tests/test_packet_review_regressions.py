import random
from dataclasses import replace

import pytest

from agents.defaults import make_heuristic
from agents.determinization import DeterminizationWrapper
from agents.random_agent import RandomAgent
from experiments.heuristic_promotion import _heuristic_factory
from experiments.search_benchmark_runner import run_paired_model_cell
from experiments.search_benchmarking import MATRIX_PROFILES
from games.four_in_a_row.evaluation import DEFAULT_WEIGHTS
from games.four_in_a_row.game import FourInARowGame
from games.kingdomino.game import KingdominoGame
from games.kingdomino.tiles import make_all_tiles
from games.odin.cards import make_deck
from games.odin.game import OdinGame
from games.solitaire.game import SolitaireGame
from rl.search_data import SearchDataConfig, generate_search_data


def test_odin_rejects_illegal_opening_win_before_mutation():
    game = OdinGame(seed=0, point_limit=1)
    state = game.initial_state()
    hand = tuple(state.hands[state.current_player])
    for move in [("PLAY", hand), ("PLAY", (hand[0], hand[0])), ("PASS",), ("KEEP", hand[0])]:
        before = state._snapshot()
        assert move not in game.legal_actions(state)
        with pytest.raises(ValueError, match="Illegal Odin"):
            game.apply_action(state, move)
        assert before == state._snapshot()
        assert not game.is_terminal(state)


def test_odin_particle_keys_distinguish_public_trick_discards():
    game = OdinGame(seed=0)
    first = game.initial_state()
    pid = first.current_player
    second = first.copy()
    played = first.hands[pid][0]
    alternative = next(card for card in make_deck() if all(card not in h for h in first.hands))
    second.hands[pid].remove(played)
    second.hands[pid].append(alternative)
    for state, card in [(first, played), (second, alternative)]:
        game.apply_action(state, ("PLAY", (card,)))
        game.apply_action(state, ("PASS",))
    assert alternative in game.sample_determinization(first, pid, random.Random(0)).hands[1 - pid]
    assert game.information_state_key(first, pid) != game.information_state_key(second, pid)


def test_kingdomino_partial_draws_with_different_next_rows_have_different_exact_keys():
    game = KingdominoGame(num_players=2, seed=0)
    first = game.initial_state()
    while not game.is_chance_node(first):
        game.apply_action(first, game.legal_actions(first)[0])
    second = first.copy()
    dealt = {t.tile_id for t in first.tile_stack} | {s.tile.tile_id for s in first.draft_slots}
    second.tile_stack[0] = next(tile for tile in make_all_tiles() if tile.tile_id not in dealt)
    for state in (first, second):
        game.apply_action(state, ("DRAW_TILE", state.tile_stack[0]))
    assert game.state_key(first) != game.state_key(second)
    for state in (first, second):
        while game.is_chance_node(state):
            game.apply_action(state, ("DRAW_TILE", state.tile_stack[0]))
    assert [s.tile for s in first.draft_slots] != [s.tile for s in second.draft_slots]


def test_solitaire_sampled_world_keeps_known_stock_cycle_repetition():
    game = SolitaireGame(seed=19)
    state = game.initial_state()
    while not game.is_terminal(state):
        move = next(a for a in game.legal_actions(state) if a.kind in {"RESET_STOCK", "DRAW_STOCK"})
        sampled = game.sample_determinization(state, 0, random.Random(7))
        game.apply_action(state, move)
        game.apply_action(sampled, move)
        assert game.terminal_reason(sampled) == game.terminal_reason(state)
    assert state.turn == 90 and game.terminal_reason(state) == "repeated_position"


def test_identical_paired_benchmark_keys_cannot_double_count_games():
    with pytest.raises(ValueError, match="distinct model keys"):
        run_paired_model_cell(
            game_key="four_in_a_row",
            model_a="random",
            model_b="random",
            profile=MATRIX_PROFILES["tiny"],
            seed=19,
            max_turns=100,
            pimc_worlds=1,
            base_games=1,
        )


def test_scored_multiplayer_policy_uses_deployed_guard():
    game = FourInARowGame()
    state = game.initial_state()
    for col in [0, 6, 1, 6, 5, 6]:
        game.apply_action(state, col)
    weights = {k: v if k == "scale" else 0 for k, v in DEFAULT_WEIGHTS.items()}
    scored = _heuristic_factory(weights, "candidate")(game, 19)
    deployed = make_heuristic(game=game, weights=weights)
    assert scored.select_action(game, state) == deployed.select_action(game, state) == 6


def random_teacher(pid, seed):
    return RandomAgent(seed=seed)


def test_discarded_episodes_cannot_consume_dedupe_keys():
    cfg = SearchDataConfig(seed=4, games=2, max_turns=22)
    game = FourInARowGame()
    all_rows, _ = generate_search_data(game, random_teacher, config=cfg)
    dedup, _ = generate_search_data(game, random_teacher, config=replace(cfg, dedupe=True))
    assert {row.metadata["game_index"] for row in all_rows} == {1}
    assert [row.turn for row in dedup] == [row.turn for row in all_rows]


def test_training_rejects_connect_five_rows_and_failed_terminal_targets():
    from rl.four_in_a_row_data import prepare_search_training_examples
    from rl.provenance import validate_learning_examples

    opts = dict(mirror_augment=False, tactical_oversample=0, tactical_target_override=False)
    rows, _ = generate_search_data(
        FourInARowGame(connect=5), random_teacher, config=SearchDataConfig(seed=19)
    )
    assert rows[0].metadata["board_rules"]["connect"] == 5
    with pytest.raises(ValueError, match="board rules"):
        prepare_search_training_examples(rows, **opts)
    rows, _ = generate_search_data(
        FourInARowGame(), random_teacher, config=SearchDataConfig(seed=19)
    )
    row = rows[0]
    assert validate_learning_examples(rows, "four_in_a_row")
    legacy = {key: value for key, value in row.metadata.items() if key != "board_rules"}
    assert not validate_learning_examples([replace(row, metadata=legacy)], "four_in_a_row")
    with pytest.raises(ValueError, match="terminal value provenance"):
        prepare_search_training_examples(
            [replace(row, metadata={**row.metadata, "terminal_reason": "runner_failure"})], **opts
        )


def test_search_data_uses_all_world_votes_and_stable_tie_break():
    class VotingTeacher(RandomAgent):
        calls = 0

        def select_action(self, game, state):
            self.calls += 1
            actions = game.legal_actions(state)
            return actions[int(len(actions) > 1 and self.calls % 3 == 0)]

    def factory(pid, seed):
        return DeterminizationWrapper(VotingTeacher(seed=seed), num_worlds=3, seed=seed)

    rows, _ = generate_search_data(FourInARowGame(), factory, config=SearchDataConfig(seed=19))
    assert rows[0].policy_target == pytest.approx([2 / 3, 1 / 3, 0, 0, 0, 0, 0])
    assert rows[0].metadata["target_source"] == "world_votes"
    tied = DeterminizationWrapper(VotingTeacher(seed=19), num_worlds=2, seed=19)
    tied.inner.calls = 2
    game = FourInARowGame()
    assert tied.select_action(game, game.initial_state()) == 1
