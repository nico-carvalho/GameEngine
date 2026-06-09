"""Tests for the Schotten Totten game implementation."""

import random
from itertools import combinations

from agents.defaults import create_agent
from agents.heuristic_agent import HeuristicAgent
from experiments.match_runner import run_match
from games.schotten_totten.cards import (
    ALL_CARD_KEYS,
    ClanCard,
    CombinationRank,
    cards_to_key,
    combination_power,
)
from games.schotten_totten.game import SchottenTottenGame
from games.schotten_totten.state import (
    HAND_SIZE,
    NUM_FRONTIERS,
    SchottenTottenState,
    _completion_can_beat,
)


def _brute_completion_can_beat(
    opp_key,
    unrevealed_key,
    needed,
    player_power,
    player_sum,
):
    for completion in combinations(unrevealed_key, needed):
        full_key = tuple(sorted(opp_key + completion))
        power, card_sum = combination_power(full_key)
        if power > player_power or (power == player_power and card_sum > player_sum):
            return True
    return False


class TestCards:
    def test_straight_flush(self):
        cards = [ClanCard(1, "red"), ClanCard(2, "red"), ClanCard(3, "red")]
        power, csum = combination_power(cards_to_key(cards))
        assert power == CombinationRank.STRAIGHT_FLUSH
        assert csum == 6

    def test_three_of_a_kind(self):
        cards = [ClanCard(5, "red"), ClanCard(5, "blue"), ClanCard(5, "green")]
        power, csum = combination_power(cards_to_key(cards))
        assert power == CombinationRank.THREE_OF_A_KIND
        assert csum == 15

    def test_flush(self):
        cards = [ClanCard(1, "red"), ClanCard(4, "red"), ClanCard(7, "red")]
        power, csum = combination_power(cards_to_key(cards))
        assert power == CombinationRank.FLUSH
        assert csum == 12

    def test_straight(self):
        cards = [ClanCard(3, "red"), ClanCard(4, "blue"), ClanCard(5, "green")]
        power, csum = combination_power(cards_to_key(cards))
        assert power == CombinationRank.STRAIGHT
        assert csum == 12

    def test_high_card(self):
        cards = [ClanCard(1, "red"), ClanCard(4, "blue"), ClanCard(9, "green")]
        power, csum = combination_power(cards_to_key(cards))
        assert power == CombinationRank.HIGH_CARD
        assert csum == 14

    def test_incomplete_hand(self):
        cards = [ClanCard(1, "red"), ClanCard(2, "red")]
        power, csum = combination_power(cards_to_key(cards))
        assert power == 0 and csum == 0

    def test_completion_can_beat_index_matches_bruteforce(self):
        rng = random.Random(17)
        cards = list(ALL_CARD_KEYS)
        thresholds = [(rank, total) for rank in range(5) for total in (6, 15, 24, 27)]
        for opp_size in (0, 1, 2):
            needed = 3 - opp_size
            for _ in range(25):
                opp_key = tuple(sorted(rng.sample(cards, opp_size)))
                remaining = [card for card in cards if card not in opp_key]
                hidden = set(rng.sample(remaining, 8))
                unrevealed_key = tuple(card for card in remaining if card not in hidden)
                for player_power, player_sum in thresholds:
                    assert _completion_can_beat(
                        opp_key,
                        unrevealed_key,
                        needed,
                        player_power,
                        player_sum,
                    ) == _brute_completion_can_beat(
                        opp_key,
                        unrevealed_key,
                        needed,
                        player_power,
                        player_sum,
                    )


class TestState:
    def test_initial_state(self):
        state = SchottenTottenState(seed=42)
        assert len(state.hands[0]) == HAND_SIZE
        assert len(state.hands[1]) == HAND_SIZE
        assert len(state.frontiers) == NUM_FRONTIERS
        assert state.current_player_id == 0
        assert not state.is_over

    def test_legal_moves_include_play(self):
        state = SchottenTottenState(seed=42)
        moves = state.legal_moves()
        play_moves = [m for m in moves if m[0] == "PLAY"]
        assert len(play_moves) > 0

    def test_apply_undo_play(self):
        state = SchottenTottenState(seed=42)
        hand_before = list(state.hands[0])
        moves = state.legal_play_moves()
        move = moves[0]
        token = state.apply_move(move)
        # After PLAY, the player may optionally claim before drawing.
        assert state._claim_pending is True
        assert ("PASS_CLAIM",) in state.legal_moves()
        assert state.current_player_id == 0
        state.undo_move(token)
        assert state.current_player_id == 0
        assert state.hands[0] == hand_before
        assert not state._claim_pending
        assert not state._draw_pending

    def test_draw_after_play(self):
        """After PLAY and claim-pass, a DRAW action resolves the chance node."""
        state = SchottenTottenState(seed=42)
        moves = state.legal_play_moves()
        state.apply_move(moves[0])
        assert state._claim_pending
        state.apply_move(("PASS_CLAIM",))
        assert state._draw_pending
        card = state.deck.cards[0]
        state.apply_move(("DRAW", card))
        assert not state._draw_pending
        assert state.current_player_id == 1

    def test_claim_handoff_checks_next_player_no_legal_draw(self):
        state = SchottenTottenState(seed=42)
        state.deck.cards = []
        state.hands = [[], []]
        state.current_player_id = 0
        state.winner = None

        for card in [ClanCard(7, "red"), ClanCard(8, "red"), ClanCard(9, "red")]:
            state.frontiers[0].sides[0].add_card(card)
        for card in [ClanCard(1, "blue"), ClanCard(2, "blue"), ClanCard(3, "blue")]:
            state.frontiers[0].sides[1].add_card(card)

        assert ("CLAIM", 0) in state.legal_moves()
        state.apply_move(("CLAIM", 0))
        state.apply_move(("PASS_CLAIM",))

        assert state.current_player_id == 1
        assert state.legal_moves() == []
        assert state.is_over
        assert state.winner == -1

    def test_deck_empty_skips_player_with_no_moves_to_pending_claims(self):
        state = SchottenTottenState(seed=42)
        state.deck.cards = []
        state.hands = [[], []]
        state.current_player_id = 0
        state.winner = None

        for card in [ClanCard(7, "red"), ClanCard(8, "red"), ClanCard(9, "red")]:
            state.frontiers[0].sides[0].add_card(card)
        for card in [ClanCard(1, "blue"), ClanCard(2, "blue"), ClanCard(3, "blue")]:
            state.frontiers[0].sides[1].add_card(card)
        for card in [ClanCard(6, "green"), ClanCard(7, "green"), ClanCard(8, "green")]:
            state.frontiers[1].sides[0].add_card(card)
        for card in [ClanCard(1, "yellow"), ClanCard(2, "yellow"), ClanCard(3, "yellow")]:
            state.frontiers[1].sides[1].add_card(card)

        assert ("CLAIM", 0) in state.legal_moves()
        state.apply_move(("CLAIM", 0))
        state.apply_move(("PASS_CLAIM",))

        assert not state.is_over
        assert state.current_player_id == 0
        assert ("CLAIM", 1) in state.legal_moves()

    def test_deck_empty_no_play_claims_do_not_offer_pass(self):
        state = SchottenTottenState(seed=42)
        state.deck.cards = []
        state.hands = [[], []]
        state.current_player_id = 0
        state.winner = None

        for card in [ClanCard(8, "red"), ClanCard(8, "blue"), ClanCard(8, "green")]:
            state.frontiers[0].sides[0].add_card(card)
        for card in [ClanCard(7, "red"), ClanCard(7, "blue"), ClanCard(7, "green")]:
            state.frontiers[0].sides[1].add_card(card)

        assert state.legal_moves() == [("CLAIM", 0)]


class TestGame:
    def test_game_interface(self):
        game = SchottenTottenGame(seed=42)
        assert game.name == "Schotten Totten"
        assert game.num_players == 2

        state = game.initial_state()
        assert not game.is_terminal(state)

        actions = game.legal_actions(state)
        assert len(actions) > 0

        undo = game.apply_action(state, actions[0])
        game.undo_action(state, undo)

    def test_clone_state(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        clone = game.clone_state(state)
        actions = game.legal_actions(state)
        game.apply_action(state, actions[0])
        # Clone should be unaffected
        assert game.current_player(clone) == 0

    def test_render(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        text = game.render_state(state)
        assert "Turn" in text
        assert "F0" in text

    def test_chance_node_after_play(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        actions = game.legal_actions(state)
        play_actions = [a for a in actions if a[0] == "PLAY"]
        game.apply_action(state, play_actions[0])
        assert not game.is_chance_node(state)
        assert ("PASS_CLAIM",) in game.legal_actions(state)
        game.apply_action(state, ("PASS_CLAIM",))
        assert game.is_chance_node(state)
        outcomes = game.chance_outcomes(state)
        assert len(outcomes) > 0
        assert abs(sum(p for _, p in outcomes) - 1.0) < 1e-6

    def test_forced_action_returns_deck_empty_no_play_claim(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        state.deck.cards = []
        state.hands = [[], []]
        state.current_player_id = 0

        for card in [ClanCard(8, "red"), ClanCard(8, "blue"), ClanCard(8, "green")]:
            state.frontiers[0].sides[0].add_card(card)
        for card in [ClanCard(7, "red"), ClanCard(7, "blue"), ClanCard(7, "green")]:
            state.frontiers[0].sides[1].add_card(card)

        actions = game.legal_actions(state)
        assert game.forced_action(state, 0, actions) == ("CLAIM", 0)
        assert HeuristicAgent().select_action(game, state) == ("CLAIM", 0)

    def test_heuristic_match_avoids_empty_deck_claim_pass_loop(self):
        from games.schotten_totten.evaluation import evaluate

        seed = 430001
        game = SchottenTottenGame(seed=seed)
        looping_weights = {
            "claimed_frontiers": 0.3442373521665394,
            "winning_paths": 0.05924413861851414,
            "imminent_threats": 0.41581158294041454,
            "combination_potential": 0.7884356864133089,
            "board_pressure": 0.15218207473602846,
            "virtual_claimables": 0.11159323008847843,
            "hand_quality": 0.0,
            "threat_max": 0.4157106335826546,
            "dead_card_awareness": 0.2700036408853963,
            "tempo": 0.07642983189642831,
            "color_diversity": 0.0,
        }

        candidate = HeuristicAgent(
            evaluator=lambda g, state, pid: evaluate(
                g, state, pid, weights=looping_weights
            ),
            label="Candidate",
        )
        opponent = create_agent("heuristic_tuned", game=game)

        result = run_match(
            game,
            [opponent, candidate],
            chance_seed=seed,
            determinization_seed=seed,
            strict=True,
            strict_reproducible=True,
            pimc_worlds=1,
            max_turns=500,
        )
        assert result.terminated_cleanly
        assert result.num_turns < 500
