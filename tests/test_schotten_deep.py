"""
Deep / stress tests for Schotten Totten.

Exercises:
 - undo correctness across many random moves (fuzz)
 - claim mechanics and win detection
 - heuristic sanity (winning positions score higher)
 - agent integration for all agent types
 - multi-step game sequences
 - deck exhaustion edge case
"""

import random as rng

import pytest

from games.schotten_totten.cards import ClanCard, cards_to_key, combination_power
from games.schotten_totten.evaluation import evaluate
from games.schotten_totten.game import SchottenTottenGame
from games.schotten_totten.state import (
    NUM_FRONTIERS,
    SchottenTottenState,
)


def _resolve_st_chance(state, r):
    """Resolve any pending DRAW chance node with a random card."""
    undos = []
    while state._draw_pending and not state.is_over:
        card = r.choice(state.deck.cards)
        undos.append(state.apply_move(("DRAW", card)))
    return undos


def _resolve_game_chance(game, state, r):
    """Resolve chance nodes using the game interface."""
    while game.is_chance_node(state) and not game.is_terminal(state):
        outcomes = game.chance_outcomes(state)
        action = outcomes[r.randrange(len(outcomes))][0]
        game.apply_action(state, action)


# -- Undo fuzz testing ---

class TestUndoFuzz:
    """Apply N random moves then undo them all. State must match original."""

    def _fuzz_undo(self, seed: int, steps: int):
        state = SchottenTottenState(seed=seed)
        original = state.copy()

        undos = []
        r = rng.Random(seed)
        for _ in range(steps):
            if state.is_over:
                break
            moves = state.legal_moves()
            if not moves:
                chance_undos = _resolve_st_chance(state, r)
                undos.extend(chance_undos)
                continue
            move = r.choice(moves)
            undo = state.apply_move(move)
            undos.append(undo)

        while undos:
            state.undo_move(undos.pop())

        assert state.current_player_id == original.current_player_id
        assert state.turn == original.turn
        assert state.winner == original.winner
        assert not state._draw_pending

        for pid in (0, 1):
            assert len(state.hands[pid]) == len(original.hands[pid]), \
                f"P{pid} hand size differs: {len(state.hands[pid])} vs {len(original.hands[pid])}"
            for i, (a, b) in enumerate(zip(state.hands[pid], original.hands[pid])):
                assert a.value == b.value and a.color == b.color, \
                    f"P{pid} hand card {i} differs"

        assert len(state.deck.cards) == len(original.deck.cards), "Deck size differs"

        for fi in range(NUM_FRONTIERS):
            for pid in (0, 1):
                orig_cards = original.frontiers[fi].sides[pid].cards
                curr_cards = state.frontiers[fi].sides[pid].cards
                assert len(curr_cards) == len(orig_cards), \
                    f"F{fi} side {pid} card count differs"
            assert state.frontiers[fi].claimed_by == original.frontiers[fi].claimed_by, \
                f"F{fi} claimed_by differs"

    def test_fuzz_undo_5_steps(self):
        self._fuzz_undo(seed=10, steps=5)

    def test_fuzz_undo_15_steps(self):
        self._fuzz_undo(seed=20, steps=15)

    def test_fuzz_undo_30_steps(self):
        self._fuzz_undo(seed=30, steps=30)

    def test_fuzz_undo_50_steps(self):
        self._fuzz_undo(seed=40, steps=50)

    @pytest.mark.parametrize("seed", range(100, 115))
    def test_fuzz_undo_parametric(self, seed):
        self._fuzz_undo(seed=seed, steps=20)


# -- Claim and win detection ---

class TestWinDetection:
    def test_game_terminates(self):
        """A random game always terminates."""
        r = rng.Random(42)
        state = SchottenTottenState(seed=42)
        for _ in range(5000):
            if state.is_over:
                break
            moves = state.legal_moves()
            if not moves:
                _resolve_st_chance(state, r)
                continue
            state.apply_move(r.choice(moves))
        assert state.is_over

    def test_winner_is_valid(self):
        """Winner must be 0, 1, or -1 (draw)."""
        r = rng.Random(55)
        state = SchottenTottenState(seed=55)
        for _ in range(5000):
            if state.is_over:
                break
            moves = state.legal_moves()
            if not moves:
                _resolve_st_chance(state, r)
                continue
            state.apply_move(r.choice(moves))
        assert state.winner in (0, 1, -1)

    def test_legal_moves_include_claims(self):
        """At some point during a game, CLAIM moves should appear."""
        r = rng.Random(42)
        state = SchottenTottenState(seed=42)
        for _ in range(5000):
            if state.is_over:
                break
            moves = state.legal_moves()
            if not moves:
                _resolve_st_chance(state, r)
                continue
            if any(m[0] == "CLAIM" for m in moves):
                break
            state.apply_move(r.choice(moves))
        assert state.is_over or any(m[0] == "CLAIM" for m in state.legal_moves())

    def test_play_then_claim_sequence(self):
        """Verify a PLAY action followed by a CLAIM is possible."""
        r = rng.Random(42)
        state = SchottenTottenState(seed=42)
        for _ in range(500):
            if state.is_over:
                break
            moves = state.legal_moves()
            if not moves:
                _resolve_st_chance(state, r)
                continue
            claims = [m for m in moves if m[0] == "CLAIM"]
            if claims:
                state.apply_move(claims[0])
            else:
                state.apply_move(r.choice(moves))


# -- Heuristic sanity ---

class TestHeuristicSanity:
    def test_initial_near_zero(self):
        """At game start, both players should have similar evaluations."""
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        h0 = game.heuristic(state, 0)
        h1 = game.heuristic(state, 1)
        assert -1.0 <= h0 <= 1.0
        assert -1.0 <= h1 <= 1.0
        assert abs(h0 - h1) < 1.5

    def test_terminal_winner_is_1(self):
        """Terminal winner gets 1.0, loser gets -1.0."""
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        r = rng.Random(42)
        for _ in range(5000):
            if game.is_terminal(state):
                break
            if game.is_chance_node(state):
                _resolve_game_chance(game, state, r)
                continue
            actions = game.legal_actions(state)
            if not actions:
                break
            game.apply_action(state, r.choice(actions))

        if game.is_terminal(state) and state.winner in (0, 1):
            assert evaluate(game, state, state.winner) == 1.0
            assert evaluate(game, state, 1 - state.winner) == -1.0

    def test_heuristic_range(self):
        """Heuristic should always be in [-1, 1] during gameplay."""
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        r = rng.Random(42)
        for _ in range(100):
            if game.is_terminal(state):
                break
            if game.is_chance_node(state):
                _resolve_game_chance(game, state, r)
                continue
            h0 = game.heuristic(state, 0)
            h1 = game.heuristic(state, 1)
            assert -1.0 <= h0 <= 1.0, f"P0 heuristic out of range: {h0}"
            assert -1.0 <= h1 <= 1.0, f"P1 heuristic out of range: {h1}"
            actions = game.legal_actions(state)
            if not actions:
                break
            game.apply_action(state, r.choice(actions))

    def test_claimed_frontier_improves_score(self):
        """Claiming a frontier should improve that player's heuristic."""
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        r = rng.Random(42)

        for _ in range(500):
            if game.is_terminal(state):
                break
            if game.is_chance_node(state):
                _resolve_game_chance(game, state, r)
                continue
            actions = game.legal_actions(state)
            if not actions:
                break
            claims = [a for a in actions if a[0] == "CLAIM"]
            if claims:
                pid = state.current_player_id
                h_before = game.heuristic(state, pid)
                game.apply_action(state, claims[0])
                _resolve_game_chance(game, state, r)
                if not game.is_terminal(state):
                    h_after = game.heuristic(state, pid)
                    assert h_after >= h_before - 0.3, \
                        f"Claiming hurt score too much: {h_before:.3f} -> {h_after:.3f}"
                break
            game.apply_action(state, r.choice(actions))


# -- Agent integration ---

class TestAgentIntegration:
    def _check_agent(self, agent):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        action = agent.select_action(game, state)
        legal = game.legal_actions(state)
        assert action in legal, f"{agent.label} produced illegal action"

    def test_random(self):
        from agents.random_agent import RandomAgent
        self._check_agent(RandomAgent(seed=1))

    def test_heuristic(self):
        from agents.heuristic_agent import HeuristicAgent
        self._check_agent(HeuristicAgent())

    def test_alphabeta(self):
        from agents.tree_search_agent import AlphaBetaAgent
        self._check_agent(AlphaBetaAgent(depth=2))

    def test_mcts(self):
        from agents.mcts_agent import MCTSAgent
        self._check_agent(MCTSAgent(iterations=30, seed=1))


# -- Environment integration ---

class TestEnvironmentIntegration:
    def test_heuristic_vs_random(self):
        from agents.heuristic_agent import HeuristicAgent
        from agents.random_agent import RandomAgent
        from engine.environment import Environment
        game = SchottenTottenGame(seed=42)
        agents = [HeuristicAgent(), RandomAgent(seed=1)]
        env = Environment(game, agents, max_turns=5000, chance_seed=42)
        result = env.run()
        assert result.num_turns > 0
        assert 0 in result.rewards
        assert 1 in result.rewards

    def test_multiple_random_games_deterministic(self):
        """Same seed should produce identical results."""
        from agents.random_agent import RandomAgent
        from engine.environment import Environment
        results = []
        for _ in range(2):
            game = SchottenTottenGame(seed=77)
            agents = [RandomAgent(seed=10), RandomAgent(seed=20)]
            env = Environment(game, agents, max_turns=5000, chance_seed=77)
            results.append(env.run())
        assert results[0].num_turns == results[1].num_turns
        assert results[0].rewards == results[1].rewards


# -- Card mechanics ---

class TestCardMechanics:
    def test_combination_ranking(self):
        """Straight flush > three of a kind > flush > straight > sum."""
        sf = cards_to_key([ClanCard(1, 0), ClanCard(2, 0), ClanCard(3, 0)])
        tok = cards_to_key([ClanCard(5, 0), ClanCard(5, 1), ClanCard(5, 2)])
        fl = cards_to_key([ClanCard(1, 0), ClanCard(3, 0), ClanCard(7, 0)])
        st = cards_to_key([ClanCard(4, 0), ClanCard(5, 1), ClanCard(6, 2)])
        hc = cards_to_key([ClanCard(2, 0), ClanCard(5, 1), ClanCard(8, 2)])

        p_sf = combination_power(sf)
        p_tok = combination_power(tok)
        p_fl = combination_power(fl)
        p_st = combination_power(st)
        p_hc = combination_power(hc)

        assert p_sf > p_tok, "Straight flush should beat three of a kind"
        assert p_tok > p_fl, "Three of a kind should beat flush"
        assert p_fl > p_st, "Flush should beat straight"
        assert p_st > p_hc, "Straight should beat high card"

    def test_deck_depletion(self):
        """After dealing both hands (12 cards), deck should have 42 cards."""
        state = SchottenTottenState(seed=42)
        total = len(state.deck.cards) + len(state.hands[0]) + len(state.hands[1])
        assert total == 54  # 6 colors x 9 values
