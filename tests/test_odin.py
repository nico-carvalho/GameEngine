"""Unit tests for the Odin card game implementation."""


from games.odin.cards import (
    combined_value,
    is_uniform,
    make_deck,
    valid_plays,
)
from games.odin.evaluation import evaluate
from games.odin.game import OdinGame
from games.odin.state import OdinState, Phase


def _resolve_odin_chance(state, r):
    """Resolve DEALING chance nodes with random cards."""
    while state.phase == Phase.DEALING and not state.is_over:
        card = r.choice(state._deal_deck)
        state.apply_move(("DEAL", card))


def _resolve_game_chance(game, state, r):
    """Resolve chance nodes using the game interface."""
    while game.is_chance_node(state) and not game.is_terminal(state):
        outcomes = game.chance_outcomes(state)
        action = outcomes[r.randrange(len(outcomes))][0]
        game.apply_action(state, action)


# -- Card utilities ---

class TestCards:
    def test_deck_size(self):
        deck = make_deck()
        assert len(deck) == 54
        assert len(set(deck)) == 54

    def test_combined_value_single(self):
        assert combined_value([(7, 0)]) == 7

    def test_combined_value_two(self):
        assert combined_value([(7, 0), (3, 1)]) == 73

    def test_combined_value_three(self):
        assert combined_value([(6, 0), (4, 1), (2, 2)]) == 642

    def test_combined_value_same(self):
        assert combined_value([(5, 0), (5, 1), (5, 2)]) == 555

    def test_combined_value_ordering(self):
        assert combined_value([(2, 0), (6, 1), (4, 2)]) == 642

    def test_is_uniform_empty(self):
        assert is_uniform([]) is True

    def test_is_uniform_single(self):
        assert is_uniform([(3, 0)]) is True

    def test_is_uniform_same_color(self):
        assert is_uniform([(1, 0), (5, 0), (9, 0)]) is True

    def test_is_uniform_same_value(self):
        assert is_uniform([(3, 0), (3, 1), (3, 2)]) is True

    def test_is_uniform_mixed(self):
        assert is_uniform([(1, 0), (2, 1)]) is False

    def test_valid_plays_trick_start_singletons(self):
        """With no matching colors/values the only trick-start plays are singletons."""
        hand = [(1, 0), (5, 1), (9, 2)]
        plays = valid_plays(hand, table_count=0, table_value=0)
        assert len(plays) == 3
        for p in plays:
            assert len(p) == 1

    def test_valid_plays_trick_start_multi_card(self):
        """First play of a trick may include multi-card combos (same color
        or same value), per Odin's rule ``Jouer une carte ou plusieurs cartes``."""
        hand = [(3, 0), (5, 0), (7, 0), (5, 1), (5, 2)]
        plays = valid_plays(hand, table_count=0, table_value=0)
        play_sizes = sorted({len(p) for p in plays})
        assert 1 in play_sizes
        assert any(len(p) >= 2 for p in plays), "expected multi-card plays at trick start"

        for p in plays:
            colors = {c[1] for c in p}
            values = {c[0] for c in p}
            assert len(colors) == 1 or len(values) == 1

        assert ("PLAY" not in plays)
        plays_as_sets = {tuple(sorted(p)) for p in plays}
        assert tuple(sorted([(3, 0), (5, 0), (7, 0)])) in plays_as_sets
        assert tuple(sorted([(5, 0), (5, 1), (5, 2)])) in plays_as_sets

    def test_valid_plays_same_count_or_plus_one(self):
        hand = [(3, 0), (3, 1), (5, 0), (7, 0)]
        plays = valid_plays(hand, table_count=1, table_value=4)
        for p in plays:
            assert len(p) in (1, 2)
            assert combined_value(list(p)) > 4

    def test_valid_plays_color_constraint(self):
        hand = [(2, 0), (3, 0), (5, 0)]
        plays = valid_plays(hand, table_count=2, table_value=30)
        for p in plays:
            assert len(p) in (2, 3)
            colors = set(c[1] for c in p)
            values = set(c[0] for c in p)
            assert len(colors) == 1 or len(values) == 1


# -- State ---

class TestState:
    def test_initial_state(self):
        state = OdinState(num_players=3, seed=42)
        assert state.num_players == 3
        assert state.phase == Phase.PLAY_OR_PASS
        assert all(len(h) == 9 for h in state.hands)
        assert state.table == []

    def test_play_single_card(self):
        state = OdinState(num_players=2, seed=42)
        moves = state.legal_moves()
        play_moves = [m for m in moves if m[0] == "PLAY"]
        assert len(play_moves) > 0

        move = play_moves[0]
        pid_before = state.current_player
        hand_size_before = len(state.hands[pid_before])

        state.apply_move(move)
        assert len(state.hands[pid_before]) == hand_size_before - 1
        assert len(state.table) == 1

    def test_emptying_hand_over_single_table_card_does_not_keep_center(self):
        state = OdinState(num_players=2, point_limit=1, seed=42)
        state.current_player = 0
        state.hands = [[(6, 0)], [(2, 0), (3, 1)]]
        state.table = [(5, 2)]
        state.table_value = 5
        state.last_player = 1
        snapshot = state.copy()

        action = ("PLAY", ((6, 0),))
        assert action in state.legal_moves()

        undo = state.apply_move(action)

        assert state.phase == Phase.GAME_OVER
        assert state.hands[0] == []
        assert (5, 2) not in state.hands[0]
        assert undo["auto_kept"] is None

        state.undo_move(undo)
        assert state.hands == snapshot.hands
        assert state.table == snapshot.table
        assert state.phase == snapshot.phase

    def test_emptying_hand_over_multi_card_table_skips_keep_phase(self):
        state = OdinState(num_players=2, point_limit=1, seed=42)
        state.current_player = 0
        state.hands = [[(5, 2), (5, 3)], [(2, 0), (3, 1)]]
        state.table = [(4, 0), (4, 1)]
        state.table_value = 44
        state.last_player = 1
        snapshot = state.copy()

        action = ("PLAY", ((5, 2), (5, 3)))
        assert action in state.legal_moves()

        undo = state.apply_move(action)

        assert state.phase == Phase.GAME_OVER
        assert state.pending_old_cards == []
        assert state.hands[0] == []

        state.undo_move(undo)
        assert state.hands == snapshot.hands
        assert state.table == snapshot.table
        assert state.phase == snapshot.phase

    def test_emptying_hand_in_three_player_game_does_not_keep_center(self):
        state = OdinState(num_players=3, point_limit=1, seed=42)
        state.current_player = 0
        state.hands = [[(6, 0)], [(2, 0), (3, 1)], [(4, 0), (4, 1), (4, 2)]]
        state.table = [(5, 2)]
        state.table_value = 5
        state.last_player = 2
        snapshot = state.copy()

        action = ("PLAY", ((6, 0),))
        assert action in state.legal_moves()

        undo = state.apply_move(action)

        assert state.phase == Phase.GAME_OVER
        assert state.hands[0] == []
        assert undo["auto_kept"] is None
        assert state.pending_old_cards == []
        assert state.scores == [0, 2, 3]

        state.undo_move(undo)
        assert state.hands == snapshot.hands
        assert state.table == snapshot.table
        assert state.phase == snapshot.phase

    def test_pass(self):
        state = OdinState(num_players=2, seed=42)
        moves = state.legal_moves()
        play_move = [m for m in moves if m[0] == "PLAY"][0]
        state.apply_move(play_move)

        moves2 = state.legal_moves()
        pass_moves = [m for m in moves2 if m[0] == "PASS"]
        assert len(pass_moves) == 1

    def test_undo_play(self):
        state = OdinState(num_players=2, seed=42)
        snapshot = state.copy()

        moves = state.legal_moves()
        play_move = [m for m in moves if m[0] == "PLAY"][0]
        undo = state.apply_move(play_move)
        state.undo_move(undo)

        assert state.hands == snapshot.hands
        assert state.table == snapshot.table
        assert state.current_player == snapshot.current_player

    def test_keep_phase(self):
        state = OdinState(num_players=2, seed=42)
        moves = state.legal_moves()
        play1 = [m for m in moves if m[0] == "PLAY"][0]
        state.apply_move(play1)

        moves2 = state.legal_moves()
        play_moves = [m for m in moves2 if m[0] == "PLAY"]
        if play_moves:
            state.apply_move(play_moves[0])
            if state.phase == Phase.KEEP:
                keep_moves = state.legal_moves()
                assert all(m[0] == "KEEP" for m in keep_moves)
                state.apply_move(keep_moves[0])
            assert state.phase == Phase.PLAY_OR_PASS

    def test_game_terminates(self):
        """Play a full game with random moves; verify termination."""
        import random as rng_mod
        r = rng_mod.Random(123)
        state = OdinState(num_players=2, point_limit=10, seed=123)
        max_turns = 2000
        for _ in range(max_turns):
            if state.is_over:
                break
            if state.phase == Phase.DEALING:
                _resolve_odin_chance(state, r)
                continue
            moves = state.legal_moves()
            if not moves:
                break
            state.apply_move(r.choice(moves))
        assert state.is_over


# -- Game interface ---

class TestOdinGame:
    def test_game_properties(self):
        game = OdinGame(num_players=4, seed=0)
        assert game.name == "Odin"
        assert game.num_players == 4

    def test_initial_state_via_game(self):
        game = OdinGame(num_players=2, seed=0)
        state = game.initial_state()
        assert not game.is_terminal(state)
        actions = game.legal_actions(state)
        assert len(actions) > 0

    def test_heuristic(self):
        game = OdinGame(num_players=2, seed=0)
        state = game.initial_state()
        h = game.heuristic(state, 0)
        assert -1.0 <= h <= 1.0

    def test_render(self):
        game = OdinGame(num_players=2, seed=0)
        state = game.initial_state()
        rendered = game.render_state(state)
        assert "Round" in rendered
        assert "P0" in rendered

    def test_full_game_random(self):
        """Full game through the Game interface with random moves."""
        import random as rng_mod
        r = rng_mod.Random(77)
        game = OdinGame(num_players=3, point_limit=10, seed=77)
        state = game.initial_state()
        for _ in range(3000):
            if game.is_terminal(state):
                break
            if game.is_chance_node(state):
                _resolve_game_chance(game, state, r)
                continue
            actions = game.legal_actions(state)
            if not actions:
                break
            game.apply_action(state, r.choice(actions))
        assert game.is_terminal(state)
        rewards = game.rewards(state)
        assert max(rewards.values()) == 1.0


# -- Evaluation ---

class TestEvaluation:
    def test_evaluate_initial(self):
        state = OdinState(num_players=2, seed=42)
        val = evaluate(state, 0)
        assert -1.0 <= val <= 1.0

    def test_evaluate_terminal(self):
        import random as rng_mod
        r = rng_mod.Random(99)
        state = OdinState(num_players=2, point_limit=5, seed=99)
        for _ in range(2000):
            if state.is_over:
                break
            if state.phase == Phase.DEALING:
                _resolve_odin_chance(state, r)
                continue
            moves = state.legal_moves()
            if not moves:
                break
            state.apply_move(r.choice(moves))
        if state.is_over:
            winner = state.winner
            assert evaluate(state, winner) == 1.0
