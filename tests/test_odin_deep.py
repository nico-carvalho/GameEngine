"""
Deep / stress tests for the Odin card game.

Exercises:
 - undo correctness across many random moves (fuzz)
 - trick-end mechanics (all pass except one)
 - round-end via uniform hand at trick start
 - KEEP phase with multiple old cards
 - multi-round score accumulation
 - edge cases with forced passes
 - heuristic sanity (better positions score higher)
 - agent integration (all agents produce legal moves)
 - action parse round-trip
 - multi-player games (3, 4, 6 players)
"""

import random as rng

import pytest

from games.odin.cards import (
    combined_value,
    valid_plays,
)
from games.odin.evaluation import evaluate, evaluate_search
from games.odin.game import OdinGame
from games.odin.state import OdinState, Phase


def _resolve_odin_chance(state, r):
    """Resolve DEALING chance nodes with random cards."""
    undos = []
    while state.phase == Phase.DEALING and not state.is_over:
        card = r.choice(state._deal_deck)
        undos.append(state.apply_move(("DEAL", card)))
    return undos


def _resolve_game_chance(game, state, r):
    """Resolve chance nodes using the game interface."""
    while game.is_chance_node(state) and not game.is_terminal(state):
        outcomes = game.chance_outcomes(state)
        action = outcomes[r.randrange(len(outcomes))][0]
        game.apply_action(state, action)


# -- Undo fuzz testing ---


class TestUndoFuzz:
    """Apply N random moves, then undo them all and verify the state
    matches the original."""

    def _fuzz_undo(self, num_players: int, seed: int, steps: int):
        state = OdinState(num_players=num_players, point_limit=100, seed=seed)
        original = state.copy()

        undos = []
        for _ in range(steps):
            if state.is_over:
                break
            if state.phase == Phase.DEALING:
                r = rng.Random(seed + len(undos))
                chance_undos = _resolve_odin_chance(state, r)
                undos.extend(chance_undos)
                continue
            moves = state.legal_moves()
            if not moves:
                break
            move = rng.Random(seed + len(undos)).choice(moves)
            undo = state.apply_move(move)
            undos.append(undo)

        while undos:
            state.undo_move(undos.pop())

        assert state.hands == original.hands, "Hands differ after undo"
        assert state.table == original.table, "Table differs after undo"
        assert state.table_value == original.table_value, "Table value differs"
        assert state.current_player == original.current_player, "Player differs"
        assert state.consecutive_passes == original.consecutive_passes
        assert state.last_player == original.last_player
        assert state.scores == original.scores, "Scores differ after undo"
        assert state.phase == original.phase, "Phase differs after undo"
        assert state.discard_pile == original.discard_pile, "Discard pile differs"

    def test_fuzz_undo_2p_10_steps(self):
        self._fuzz_undo(num_players=2, seed=100, steps=10)

    def test_fuzz_undo_2p_30_steps(self):
        self._fuzz_undo(num_players=2, seed=200, steps=30)

    def test_fuzz_undo_3p_20_steps(self):
        self._fuzz_undo(num_players=3, seed=300, steps=20)

    def test_fuzz_undo_4p_15_steps(self):
        self._fuzz_undo(num_players=4, seed=400, steps=15)

    @pytest.mark.parametrize("seed", range(500, 510))
    def test_fuzz_undo_parametric(self, seed):
        self._fuzz_undo(num_players=2, seed=seed, steps=25)


# -- Trick-end mechanics ---


class TestTrickEnd:
    def test_trick_ends_when_all_pass(self):
        """After a play, if all other players pass, the trick resets."""
        state = OdinState(num_players=2, seed=42)
        plays = [m for m in state.legal_moves() if m[0] == "PLAY"]
        state.apply_move(plays[0])
        assert len(state.table) == 1

        state.apply_move(("PASS",))

        if not state.is_over and state.phase != Phase.DEALING:
            assert state.table == [], "Table should be empty after trick end"

    def test_trick_end_3_players(self):
        """With 3 players, need 2 consecutive passes to end a trick."""
        state = OdinState(num_players=3, seed=42)

        plays = [m for m in state.legal_moves() if m[0] == "PLAY"]
        state.apply_move(plays[0])

        moves1 = state.legal_moves()
        play_moves1 = [m for m in moves1 if m[0] == "PLAY"]

        if play_moves1:
            state.apply_move(play_moves1[0])
            if state.phase == Phase.KEEP:
                keeps = state.legal_moves()
                state.apply_move(keeps[0])

            state.apply_move(("PASS",))
            assert state.consecutive_passes == 1

            if not state.is_over and state.phase not in (Phase.DEALING, Phase.GAME_OVER):
                state.apply_move(("PASS",))
                if not state.is_over and state.phase not in (Phase.DEALING, Phase.GAME_OVER):
                    assert state.consecutive_passes == 0

    def test_no_pass_at_trick_start(self):
        """At trick start (empty table), PASS should not be offered unless no valid plays."""
        state = OdinState(num_players=2, seed=42)
        moves = state.legal_moves()
        pass_moves = [m for m in moves if m[0] == "PASS"]
        play_moves = [m for m in moves if m[0] == "PLAY"]
        if play_moves:
            assert len(pass_moves) == 0, "PASS should not be available at trick start"


# -- Round-end mechanics ---


class TestRoundEnd:
    def test_scores_accumulate_across_rounds(self):
        """Play multiple rounds and verify scores accumulate."""
        r = rng.Random(42)
        state = OdinState(num_players=2, point_limit=50, seed=42)

        initial_round = state.round_num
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

        assert state.round_num > initial_round, "Should play multiple rounds"
        assert any(s > 0 for s in state.scores), "Someone should have scored"

    def test_game_ends_at_point_limit(self):
        """Game terminates when someone reaches the point limit."""
        r = rng.Random(99)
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

        assert state.is_over
        assert any(s >= state.point_limit for s in state.scores)


# -- KEEP phase ---


class TestKeepPhase:
    def test_keep_phase_triggers_with_multiple_old_cards(self):
        """Force a scenario with 2+ table cards to trigger KEEP phase."""
        r = rng.Random(42)
        state = OdinState(num_players=2, seed=42)

        keep_triggered = False
        for _ in range(500):
            if state.is_over:
                break
            if state.phase == Phase.DEALING:
                _resolve_odin_chance(state, r)
                continue
            moves = state.legal_moves()
            if not moves:
                break

            if state.phase == Phase.KEEP:
                keep_triggered = True
                assert all(m[0] == "KEEP" for m in moves)
                state.apply_move(r.choice(moves))
            else:
                state.apply_move(r.choice(moves))

        assert keep_triggered, "KEEP phase should trigger during a full game"

    def test_keep_adds_card_to_hand(self):
        """After KEEP, the chosen card should be in the player's hand."""
        r = rng.Random(42)
        state = OdinState(num_players=2, seed=42)

        for _ in range(500):
            if state.is_over:
                break
            if state.phase == Phase.DEALING:
                _resolve_odin_chance(state, r)
                continue
            moves = state.legal_moves()
            if not moves:
                break

            if state.phase == Phase.KEEP:
                pid = state.current_player
                card_to_keep = state.pending_old_cards[0]

                state.apply_move(("KEEP", card_to_keep))

                if not state.is_over and state.phase != Phase.DEALING:
                    assert card_to_keep in state.hands[pid], "Kept card should be in hand"
                break
            else:
                state.apply_move(r.choice(moves))


# -- Valid plays logic ---


class TestValidPlays:
    def test_n_plus_one_always_beats_n(self):
        assert combined_value([(1, 0), (1, 1)]) > combined_value([(9, 0)])
        assert combined_value([(1, 0), (1, 1), (1, 2)]) > combined_value([(9, 0), (9, 1)])

    def test_no_plays_possible(self):
        hand = [(1, 0)]
        plays = valid_plays(hand, table_count=1, table_value=9)
        assert len(plays) == 0

    def test_same_value_combo(self):
        hand = [(5, 0), (5, 1), (5, 2), (3, 3)]
        plays = valid_plays(hand, table_count=2, table_value=40)
        same_val_plays = [p for p in plays if len(set(c[0] for c in p)) == 1]
        assert len(same_val_plays) > 0

    def test_same_color_combo(self):
        hand = [(3, 0), (5, 0), (7, 0), (2, 1)]
        plays = valid_plays(hand, table_count=2, table_value=30)
        same_col_plays = [p for p in plays if len(set(c[1] for c in p)) == 1]
        assert len(same_col_plays) > 0

    def test_all_plays_are_legal(self):
        hand = [(1, 0), (3, 0), (5, 0), (7, 1), (7, 2), (9, 3)]
        for tc in range(0, 4):
            tv = tc * 10 if tc > 0 else 0
            plays = valid_plays(hand, table_count=tc, table_value=tv)
            for combo in plays:
                assert combined_value(list(combo)) > tv
                if tc == 0:
                    # Trick-start plays may be any size up to hand size.
                    assert 1 <= len(combo) <= len(hand)
                else:
                    assert len(combo) in (tc, tc + 1)
                if len(combo) > 1:
                    colors = set(c[1] for c in combo)
                    values = set(c[0] for c in combo)
                    assert len(colors) == 1 or len(values) == 1


# -- Heuristic sanity ---


class TestHeuristicSanity:
    def test_fewer_cards_scores_higher(self):
        state = OdinState(num_players=2, seed=42)
        state.hands[0] = state.hands[0][:3]

        score_p0 = evaluate(state, 0)
        score_p1 = evaluate(state, 1)
        assert score_p0 > score_p1, "Player with fewer cards should have higher heuristic"

    def test_uniform_hand_scores_high(self):
        state = OdinState(num_players=2, seed=42)
        state.hands[0] = [(5, 0), (5, 1), (5, 2)]

        score = evaluate(state, 0)
        assert score > 0.0, "Uniform hand should score positive"

    def test_terminal_winner_is_1(self):
        r = rng.Random(42)
        state = OdinState(num_players=2, point_limit=5, seed=42)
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
            loser = 1 - winner
            assert evaluate(state, winner) == 1.0
            assert evaluate(state, loser) == -1.0


# -- Agent integration ---


class TestAgentIntegrationOdin:
    def _check_agent(self, agent, game, state):
        action = agent.select_action(game, state)
        legal = game.legal_actions(state)
        assert action in legal, f"{agent.label} produced illegal action: {action}"

    def test_random_agent(self):
        from agents.random_agent import RandomAgent

        game = OdinGame(num_players=2, seed=42)
        state = game.initial_state()
        self._check_agent(RandomAgent(seed=1), game, state)

    def test_heuristic_agent(self):
        from agents.heuristic_agent import HeuristicAgent

        game = OdinGame(num_players=2, seed=42)
        state = game.initial_state()
        self._check_agent(HeuristicAgent(), game, state)

    def test_mcts_agent_low_iterations(self):
        from agents.mcts_agent import MCTSAgent

        game = OdinGame(num_players=2, seed=42)
        state = game.initial_state()
        self._check_agent(MCTSAgent(iterations=10, seed=1), game, state)

    def test_alphabeta_agent(self):
        from agents.tree_search_agent import AlphaBetaAgent

        game = OdinGame(num_players=2, seed=42)
        state = game.initial_state()
        self._check_agent(AlphaBetaAgent(depth=1), game, state)


# -- Environment integration ---


class TestOdinEnvironment:
    def test_odin_random_via_environment(self):
        from agents.random_agent import RandomAgent
        from engine.environment import Environment

        game = OdinGame(num_players=2, point_limit=10, seed=42)
        agents = [RandomAgent(seed=1), RandomAgent(seed=2)]
        env = Environment(game, agents, max_turns=5000, chance_seed=42)
        result = env.run()
        assert result.game_name == "Odin"
        assert result.num_turns > 0
        assert 0 in result.rewards
        assert 1 in result.rewards

    def test_odin_3p_random_via_environment(self):
        from agents.random_agent import RandomAgent
        from engine.environment import Environment

        game = OdinGame(num_players=3, point_limit=10, seed=42)
        agents = [RandomAgent(seed=i) for i in range(3)]
        env = Environment(game, agents, max_turns=5000, chance_seed=42)
        result = env.run()
        assert result.num_turns > 0

    def test_odin_heuristic_vs_random(self):
        from agents.heuristic_agent import HeuristicAgent
        from agents.random_agent import RandomAgent
        from engine.environment import Environment

        game = OdinGame(num_players=2, point_limit=10, seed=42)
        agents = [HeuristicAgent(), RandomAgent(seed=1)]
        env = Environment(game, agents, max_turns=5000, chance_seed=42)
        result = env.run()
        assert result.num_turns > 0
        assert 0 in result.rewards


# -- Multi-player ---


class TestMultiPlayer:
    @pytest.mark.parametrize("num_players", [2, 3, 4, 5, 6])
    def test_game_completes_all_player_counts(self, num_players):
        r = rng.Random(num_players * 7)
        state = OdinState(num_players=num_players, point_limit=10, seed=num_players * 7)
        for _ in range(3000):
            if state.is_over:
                break
            if state.phase == Phase.DEALING:
                _resolve_odin_chance(state, r)
                continue
            moves = state.legal_moves()
            if not moves:
                break
            state.apply_move(r.choice(moves))
        assert state.is_over, f"Game should terminate with {num_players} players"

    def test_6_player_via_environment(self):
        from agents.random_agent import RandomAgent
        from engine.environment import Environment

        game = OdinGame(num_players=6, point_limit=10, seed=42)
        agents = [RandomAgent(seed=i) for i in range(6)]
        env = Environment(game, agents, max_turns=10000, chance_seed=42)
        result = env.run()
        assert result.num_turns > 0


# -- Action parse round-trip ---


class TestParseAction:
    def test_parse_pass(self):
        game = OdinGame(num_players=2, seed=42)
        state = game.initial_state()
        parsed = game.parse_action(state, "PASS")
        assert parsed == ("PASS",)

    def test_render_then_parse_play(self):
        game = OdinGame(num_players=2, seed=42)
        state = game.initial_state()
        actions = game.legal_actions(state)
        play_actions = [a for a in actions if a[0] == "PLAY"]
        if play_actions:
            action = play_actions[0]
            rendered = game.render_action(action)
            parse_input = rendered.replace("Play [", "PLAY ").replace("]", "").strip()
            parsed = game.parse_action(state, parse_input)
            assert parsed == action, f"Round-trip failed: {action} -> {rendered} -> {parsed}"


@pytest.mark.parametrize("num_players", [2, 3, 4, 6])
def test_search_value_prices_penalties_without_partial_deal_bonuses(num_players):
    game = OdinGame(num_players=num_players, seed=42)
    state = game.initial_state()
    state._start_dealing()
    state.scores = [0] + [5] * (num_players - 1)
    before = repr(state._snapshot())
    # Five penalty points use the existing .40 / 5 card-count scale.
    assert evaluate_search(state, 0) == pytest.approx(0.4)
    assert game.search_leaf_rewards(state)[0] == pytest.approx(0.7)
    assert repr(state._snapshot()) == before
    r = rng.Random(900)
    undos = []
    for _ in range(5):
        undos.append(game.apply_action(state, game.sample_chance_action(state, r)))
        assert state.phase == Phase.DEALING
        assert evaluate_search(state, 0) == pytest.approx(0.4)
    for undo in reversed(undos):
        game.undo_action(state, undo)
    assert repr(state._snapshot()) == before


def test_search_value_is_monotone_and_bounded_in_recorded_penalties():
    state = OdinState(seed=42)
    state._start_dealing()
    state.scores = [0, 5]
    assert evaluate_search(state, 0) == pytest.approx(0.4)
    assert evaluate_search(state, 1) == pytest.approx(-0.4)
    state.scores = [1, 5]
    assert evaluate_search(state, 0) == pytest.approx(0.32)
    state.scores = [0, 100]
    assert evaluate_search(state, 0) == 1.0
    assert evaluate_search(state, 1) == -1.0


def test_ordinary_heuristic_and_custom_weights_keep_their_values():
    game = OdinGame(seed=42)
    state = game.initial_state()
    state._start_dealing()
    state.scores = [0, 5]
    assert game.heuristic(state, 0) == pytest.approx(0.6)
    assert game.heuristic(state, 1) == pytest.approx(0.55)
    assert evaluate(state, 0, weights={"score_advantage": 1.0}) == pytest.approx(0.25)
    assert game.heuristic_fast(state, 0) == pytest.approx(0.4)


def test_search_value_preserves_terminal_win_loss_and_tie():
    state = OdinState(seed=42)
    state.phase = Phase.GAME_OVER
    state.scores = [4, 15]
    assert evaluate_search(state, 0) == 1.0
    assert evaluate_search(state, 1) == -1.0
    state.scores = [15, 15]
    assert evaluate_search(state, 0) == 0.0
    assert evaluate_search(state, 1) == 0.0


def test_alphabeta_takes_round_win_without_valuing_partial_next_deal():
    from agents.tree_search_agent import AlphaBetaAgent

    game = OdinGame(seed=42)
    state = game.initial_state()
    state.current_player = 0
    state.hands = [[(1, 1), (4, 1)], [(2, 2), (6, 2), (8, 2), (8, 4), (8, 5)]]
    state.table = [(7, 1)]
    state.table_value = 7
    state.last_player = 1
    state.consecutive_passes = 0
    before = repr(state._snapshot())
    action = AlphaBetaAgent(depth=3).select_action(game, state)
    assert action == ("PLAY", ((1, 1), (4, 1)))
    assert repr(state._snapshot()) == before
    undo = game.apply_action(state, action)
    assert state.scores == [0, 5]
    assert state.phase == Phase.DEALING
    game.undo_action(state, undo)
    assert repr(state._snapshot()) == before
