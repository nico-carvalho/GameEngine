import random

import pytest

from games.checkers.game import CheckersGame
from games.checkers.state import P0_KING, P0_MAN, P1_KING, P1_MAN, CheckersState
from games.kingdomino.game import KingdominoGame
from games.kingdomino.state import Phase as KingdomPhase
from games.odin.game import OdinGame
from games.odin.state import Phase as OdinPhase
from games.schotten_totten.cards import COLORS, ClanCard
from games.schotten_totten.game import SchottenTottenGame


def checkers_board(pieces):
    board = [[0] * 10 for _ in range(10)]
    for r, c, piece in pieces:
        board[r][c] = piece
    return CheckersState(board=board)


def test_kingdomino_observation_identifies_current_tile_and_off_center_cells():
    from games.kingdomino.board import PlacedHalf
    from games.kingdomino.tiles import make_all_tiles

    game = KingdominoGame(num_players=2, seed=8)
    tiles = {tile.tile_id: tile for tile in make_all_tiles()}
    state = game.initial_state()
    state.phase = KingdomPhase.PLACEMENT
    state.placement_idx = 0
    state.placement_queue = [(0, tiles[8])]
    other = state.copy()
    other.placement_queue = [(0, tiles[29])]
    assert game.observation_tensor(state, 0) != game.observation_tensor(other, 0)
    common = next(
        action for action in game.legal_actions(state) if action in game.legal_actions(other)
    )
    game.apply_action(state, common)
    game.apply_action(other, common)
    assert game.observation_tensor(state, 0) != game.observation_tensor(other, 0)
    before = game.observation_tensor(state, 0)
    state.players[0].board.grid[(4, 0)] = PlacedHalf(tiles[8].left, 8)
    assert game.observation_tensor(state, 0) != before


def test_captured_pieces_block_king_reversal():
    game = CheckersGame()
    state = checkers_board([(5, 4, P0_KING), (4, 3, P1_MAN), (6, 5, P1_MAN)])
    before = state.position_key()
    assert {len(a.captures) for a in game.legal_actions(state)} == {1}
    assert state.position_key() == before


def test_distinct_capture_routes_have_distinct_decodable_ids():
    game = CheckersGame()
    enemies = [(6, 5), (2, 7), (5, 0), (8, 3), (0, 3), (5, 8), (6, 3)]
    state = checkers_board([(3, 0, P0_KING)] + [(r, c, P1_MAN) for r, c in enemies])
    actions = game.legal_actions(state)
    routes = [a for a in actions if a.path[-1] == (1, 6)]
    assert len(routes) == 2
    assert routes[0].captures != routes[1].captures
    codes = [game.action_to_int(state, action) for action in actions]
    assert len(set(codes)) == len(actions)
    mask = game.legal_actions_mask(state)
    assert len(mask) == game.num_distinct_actions
    for action, code in zip(actions, codes, strict=True):
        assert mask[code] == 1
        assert game.int_to_action(state, code) == action
    assert game.int_to_action(state, -1) is None
    assert game.int_to_action(state, game.num_distinct_actions) is None


def test_man_movement_resets_only_the_non_progress_clock():
    game = CheckersGame()
    state = game.initial_state()
    state.non_progress_plies = 49
    game.apply_action(state, game.legal_actions(state)[0])
    assert state.non_progress_plies == 0
    assert not game.is_terminal(state)


def test_repetition_history_changes_reuse_key():
    game = CheckersGame()
    state = game.initial_state()
    future = state.copy()
    action = game.legal_actions(state)[0]
    game.apply_action(future, action)
    other = state.copy()
    other.repetition[future.position_key()] = 2
    assert game.state_key(state) != game.state_key(other)
    game.apply_action(other, action)
    assert game.is_terminal(other)


@pytest.mark.parametrize(
    "pieces,limit",
    [
        ([(9, 0, P0_KING), (0, 9, P1_KING)], 10),
        ([(9, 0, P0_KING), (0, 1, P1_KING), (0, 5, P1_KING), (0, 9, P1_KING)], 32),
    ],
)
def test_material_endgame_clock_is_copied_and_honored(pieces, limit):
    game = CheckersGame()
    state = checkers_board(pieces)
    assert state.endgame_deadline == limit
    assert state.copy().endgame_deadline == limit
    state.ply_count = limit
    assert game.is_terminal(state)
    assert game.rewards(state) == {0: 0.5, 1: 0.5}


def test_checkers_evaluation_does_not_depend_on_legal_cache():
    game = CheckersGame()
    state = checkers_board([(5, 4, P0_MAN), (4, 3, P1_MAN), (0, 1, P1_MAN)])
    value = game.heuristic_fast(state, 0)
    game.legal_actions(state)
    assert game.heuristic_fast(state, 0) == value


def test_odin_nonleader_uniform_hand_does_not_end_hand():
    state = OdinGame(seed=1).initial_state()
    state.current_player = 1
    state.hands = [[(1, 0), (2, 0)], [(3, 0), (4, 1)]]
    state.point_limit = 1
    state._check_trick_start_win()
    assert state.phase != OdinPhase.GAME_OVER
    assert state.round_winner is None


def test_odin_hand_starter_rotates_independently_of_winner():
    state = OdinGame(num_players=3, seed=1).initial_state()
    state.hand_starter = 0
    state.current_player = 2
    state._start_dealing()
    assert state.hand_starter == state.current_player == 1
    assert state.copy().hand_starter == 1


def test_odin_keep_undo_restores_actor():
    game = OdinGame(seed=1)
    state = game.initial_state()
    state.phase = OdinPhase.KEEP
    state.current_player = 0
    state.hands = [[(3, 0), (4, 1)], [(5, 0), (6, 1)]]
    state.pending_old_cards = [(1, 0), (2, 0)]
    before = state._snapshot()
    token = game.apply_action(state, game.legal_actions(state)[0])
    game.undo_action(state, token)
    assert state._snapshot() == before


@pytest.mark.parametrize("players", [2, 3, 4])
def test_kingdomino_place_then_select_and_all_phase_undos(players):
    game = KingdominoGame(num_players=players, seed=3)
    state = game.initial_state()
    rng = random.Random(3)
    saw_place_select = False
    for _ in range(300):
        if game.is_terminal(state):
            break
        phase = state.phase
        actor = game.current_player(state)
        action = (
            game.sample_chance_action(state, rng)
            if game.is_chance_node(state)
            else rng.choice(game.legal_actions(state))
        )
        before = game.state_key(state)
        token = game.apply_action(state, action)
        after = game.state_key(state)
        if phase == KingdomPhase.PLACEMENT and state.phase == KingdomPhase.DRAFT:
            saw_place_select = True
            assert game.current_player(state) == actor
            assert any(slot.available for slot in state.draft_slots)
        game.undo_action(state, token)
        assert game.state_key(state) == before
        game.apply_action(state, action)
        assert game.state_key(state) == after
    assert game.is_terminal(state)
    assert saw_place_select


def test_schotten_completion_order_survives_clone_and_undo():
    game = SchottenTottenGame(seed=1)
    state = game.initial_state()
    frontier = state.frontiers[0]
    for pid, color in ((0, "red"), (1, "blue")):
        for value in (7, 8):
            frontier.sides[pid].add_card(ClanCard(value, color))
    state.current_player_id = 1
    state.hands = [[ClanCard(9, "red")], [ClanCard(9, "blue")]]
    occupied = {ClanCard(value, color) for value in (7, 8, 9) for color in ("red", "blue")}
    remaining = [
        ClanCard(value, color)
        for color in COLORS
        for value in range(1, 10)
        if ClanCard(value, color) not in occupied
    ]
    for hand in state.hands:
        hand.extend(remaining.pop() for _ in range(5))
    state.deck.cards = remaining
    first = state.apply_move(("PLAY", 0, 0))
    passed = state.apply_move(("PASS_CLAIM",))
    drawn = state.apply_move(("DRAW", state.deck.cards[0]))
    assert state.current_player_id == 0
    second = state.apply_move(("PLAY", 0, 0))
    assert frontier.winner() == 1
    assert state.copy().frontiers[0].winner() == 1
    state.undo_move(second)
    assert frontier.first_completed == 1
    state.undo_move(drawn)
    state.undo_move(passed)
    state.undo_move(first)
    assert frontier.first_completed is None


def test_schotten_claim_pool_does_not_use_own_hand():
    state = SchottenTottenGame(seed=1).initial_state()
    public_pool = state.claim_unrevealed_mask()
    state.hands[0] = [ClanCard(9, "B")]
    assert state.claim_unrevealed_mask() == public_pool
