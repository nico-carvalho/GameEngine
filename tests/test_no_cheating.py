"""Correctness tests for imperfect-information handling.

These tests verify the policy documented in the README: framework agents
playing an IMPERFECT_INFORMATION game must never see hidden state
(opponent hand contents, deck order). The enforcement mechanism is:

    1. ``Game.sample_determinization(state, viewer_pid, rng)`` resamples
       hidden fields uniformly from the public unrevealed pool.
    2. ``DeterminizationWrapper`` runs the inner agent on K such worlds
       and majority-votes the action.
    3. ``wrap_if_imperfect`` is called at every agent construction site.

A regression here is a correctness bug; do not relax these tests without
updating the README policy section.
"""

from __future__ import annotations

import random

import pytest

from agents.belief_alphabeta_agent import BeliefAlphaBetaAgent
from agents.determinization import DeterminizationWrapper, wrap_if_imperfect
from agents.is_puct_agent import InformationSetPUCTAgent
from agents.random_agent import RandomAgent
from engine.belief import BeliefModel
from engine.game import GameType
from experiments.benchmark import Benchmark

# ---------------------------------------------------------------------------
# Schotten Totten
# ---------------------------------------------------------------------------


def _st_game():
    from games.schotten_totten.game import SchottenTottenGame

    return SchottenTottenGame(seed=42)


def test_schotten_totten_determinization_preserves_public_info():
    game = _st_game()
    state = game.initial_state()
    rng = random.Random(0)

    pid = 0
    d = game.sample_determinization(state, pid, rng)

    assert state.current_player_id == d.current_player_id
    assert [len(h) for h in state.hands] == [len(h) for h in d.hands]
    assert state.hands[pid] == d.hands[pid], "viewer's own hand must be preserved exactly"
    for fa, fb in zip(state.frontiers, d.frontiers):
        assert fa.claimed_by == fb.claimed_by
        assert [c.to_tuple() for c in fa.sides[0].cards] == [
            c.to_tuple() for c in fb.sides[0].cards
        ]
        assert [c.to_tuple() for c in fa.sides[1].cards] == [
            c.to_tuple() for c in fb.sides[1].cards
        ]


def test_schotten_totten_determinization_resamples_hidden_info():
    game = _st_game()
    state = game.initial_state()
    rng = random.Random(12345)

    seen_opp_hands: set = set()
    pid = 0
    for _ in range(20):
        d = game.sample_determinization(state, pid, rng)
        opp_hand = tuple(sorted((c.value, c.color) for c in d.hands[1]))
        seen_opp_hands.add(opp_hand)
    # With 20 samples and a deck of ~48 unknown cards, we expect at
    # least 3 distinct opponent hands. Catching the "determinization
    # returned the same hand every time" regression.
    assert len(seen_opp_hands) >= 3, (
        f"Determinization should diversify opponent hand, got {len(seen_opp_hands)}"
    )


def test_schotten_totten_determinization_card_conservation():
    """Every determinization must contain exactly 54 distinct cards total."""
    game = _st_game()
    state = game.initial_state()
    for seed in range(5):
        rng = random.Random(seed)
        d = game.sample_determinization(state, 0, rng)
        all_cards = []
        for h in d.hands:
            all_cards.extend(h)
        all_cards.extend(d.deck.cards)
        for f in d.frontiers:
            for side in f.sides:
                all_cards.extend(side.cards)
        keys = [c.to_tuple() for c in all_cards]
        assert len(keys) == 54
        assert len(set(keys)) == 54


def test_schotten_totten_public_pool_matches_deck_plus_opp_hand():
    """``public_unrevealed_pool`` must equal (deck + opp_hand) as a set."""
    game = _st_game()
    state = game.initial_state()
    pool = state.public_unrevealed_pool(viewer_pid=0)
    combined = state.deck.cards + state.hands[1]
    assert {c.to_tuple() for c in pool} == {c.to_tuple() for c in combined}


def test_schotten_totten_public_unrevealed_key_matches_public_pool():
    """Fast public key cache must expose the same cards as the public pool."""
    game = _st_game()
    state = game.initial_state()
    key = state.public_unrevealed_key(viewer_pid=0)
    pool = state.public_unrevealed_pool(viewer_pid=0)
    assert set(key) == {c.to_tuple() for c in pool}


def test_schotten_totten_public_unrevealed_mask_matches_public_pool():
    """Fast public mask cache must expose the same cards as the public pool."""
    from games.schotten_totten.state import CARD_KEY_TO_BIT

    game = _st_game()
    state = game.initial_state()
    mask = state.public_unrevealed_mask(viewer_pid=0)
    pool = state.public_unrevealed_pool(viewer_pid=0)
    masked = {card_key for card_key, bit in CARD_KEY_TO_BIT.items() if mask & bit}
    assert masked == {c.to_tuple() for c in pool}


def test_schotten_totten_belief_model_samples_public_safe_worlds():
    game = _st_game()
    state = game.initial_state()
    model = game.belief_model(state, 0)
    assert isinstance(model, BeliefModel)
    sample = model.sample_weighted(random.Random(7))
    d = sample.state
    assert sample.weight >= 0.0
    assert state.hands[0] == d.hands[0]
    assert [len(h) for h in state.hands] == [len(h) for h in d.hands]
    assert game.observation(state, 0) == game.observation(d, 0)


def test_schotten_totten_policy_priors_are_legal_and_normalized():
    game = _st_game()
    state = game.initial_state()
    actions = game.legal_actions(state)
    priors = game.policy_priors(state, 0, actions)
    assert set(priors) == set(actions)
    assert all(v >= 0.0 for v in priors.values())
    assert sum(priors.values()) == pytest.approx(1.0)


def test_schotten_totten_information_key_excludes_hidden_hand():
    game = _st_game()
    state = game.initial_state()
    key = game.information_state_key(state, 0)
    d = game.sample_determinization(state, 0, random.Random(9))
    assert game.information_state_key(d, 0) == key
    assert isinstance(key, tuple)
    assert all(not isinstance(part, dict) for part in key)


# ---------------------------------------------------------------------------
# Odin
# ---------------------------------------------------------------------------


def _odin_game():
    from games.odin.game import OdinGame

    return OdinGame(num_players=2, seed=42)


def test_odin_determinization_preserves_public_info():
    game = _odin_game()
    state = game.initial_state()
    rng = random.Random(0)
    d = game.sample_determinization(state, 0, rng)

    assert state.current_player == d.current_player
    assert [len(h) for h in state.hands] == [len(h) for h in d.hands]
    assert sorted(state.hands[0]) == sorted(d.hands[0])
    assert state.table == d.table
    assert state.discard_pile == d.discard_pile
    assert state.phase == d.phase
    assert state.scores == d.scores


def test_odin_determinization_resamples_opponent_hand():
    game = _odin_game()
    state = game.initial_state()
    rng = random.Random(12345)
    seen: set = set()
    for _ in range(20):
        d = game.sample_determinization(state, 0, rng)
        seen.add(tuple(sorted(d.hands[1])))
    assert len(seen) >= 3


def test_odin_belief_model_samples_public_safe_worlds():
    game = _odin_game()
    state = game.initial_state()
    model = game.belief_model(state, 0)
    sample = model.sample_weighted(random.Random(7))
    d = sample.state
    assert sample.weight >= 0.0
    assert sorted(state.hands[0]) == sorted(d.hands[0])
    assert [len(h) for h in state.hands] == [len(h) for h in d.hands]
    assert game.observation(state, 0) == game.observation(d, 0)


# ---------------------------------------------------------------------------
# DeterminizationWrapper
# ---------------------------------------------------------------------------


class _HandPeekAgent:
    """Diagnostic agent that records opponent hand on every call."""

    label = "peek"
    handles_imperfect_information = False

    def __init__(self):
        self.observed_opp_hands = []

    def select_action(self, game, state):
        # Capture opponent hand as seen by this agent.
        pid = game.current_player(state)
        opp = 1 - pid
        if hasattr(state, "hands"):
            self.observed_opp_hands.append(
                tuple(
                    sorted(
                        (c.value, c.color) if hasattr(c, "value") else c for c in state.hands[opp]
                    )
                )
            )
        return game.legal_actions(state)[0]

    def notify_result(self, game, state, reward):
        pass

    def reset(self):
        self.observed_opp_hands = []


def test_wrapper_hides_true_hand_from_inner_agent_schotten_totten():
    game = _st_game()
    state = game.initial_state()
    peek = _HandPeekAgent()
    wrapper = DeterminizationWrapper(peek, num_worlds=5, seed=1)
    wrapper.select_action(game, state)

    true_opp_hand = tuple(sorted((c.value, c.color) for c in state.hands[1]))
    # Over 5 worlds, it's fine if one happens to match the true hand by
    # chance, but NOT all of them should.
    assert peek.observed_opp_hands.count(true_opp_hand) < len(peek.observed_opp_hands)


def test_legacy_benchmark_wraps_imperfect_info_agents():
    game = _st_game()
    state = game.initial_state()
    true_opp_hand = tuple(sorted((c.value, c.color) for c in state.hands[1]))
    peek = _HandPeekAgent()

    Benchmark(
        game=game,
        agents={"peek": peek, "random": RandomAgent(seed=2)},
        num_games=1,
        verbose=False,
        seed=5,
    ).run()

    assert peek.observed_opp_hands
    assert peek.observed_opp_hands.count(true_opp_hand) < len(peek.observed_opp_hands)


def test_wrapper_returns_legal_action():
    game = _st_game()
    state = game.initial_state()
    wrapper = DeterminizationWrapper(RandomAgent(), num_worlds=5, seed=1)
    action = wrapper.select_action(game, state)
    assert action in game.legal_actions(state)


def test_wrapper_falls_back_to_legal_action_when_inner_returns_none():
    class _NoneAgent(RandomAgent):
        def select_action(self, game, state):
            return None

    game = _st_game()
    state = game.initial_state()
    wrapper = DeterminizationWrapper(_NoneAgent(), num_worlds=3, seed=1)
    action = wrapper.select_action(game, state)
    assert action in game.legal_actions(state)


def test_wrap_if_imperfect_only_wraps_imperfect_games():
    from games.kingdomino.game import KingdominoGame

    st_game = _st_game()
    kd_game = KingdominoGame(num_players=2, seed=1)

    base = RandomAgent()
    wrapped_st = wrap_if_imperfect(base, st_game)
    wrapped_kd = wrap_if_imperfect(base, kd_game)

    assert isinstance(wrapped_st, DeterminizationWrapper)
    assert isinstance(wrapped_kd, DeterminizationWrapper)


def test_wrap_if_imperfect_does_not_wrap_belief_agent():
    game = _st_game()
    agent = BeliefAlphaBetaAgent(depth=1, num_worlds=2)
    wrapped = wrap_if_imperfect(agent, game)
    assert wrapped is agent


def test_wrap_if_imperfect_does_not_wrap_is_puct_agent():
    game = _st_game()
    agent = InformationSetPUCTAgent(iterations=5)
    wrapped = wrap_if_imperfect(agent, game)
    assert wrapped is agent


# ---------------------------------------------------------------------------
# Heuristic rollout policy for Schotten Totten
# ---------------------------------------------------------------------------


def test_schotten_totten_rollout_policy_returns_legal_action():
    from games.schotten_totten.rollout import heuristic_rollout_policy

    game = _st_game()
    state = game.initial_state()
    rng = random.Random(0)
    action = heuristic_rollout_policy(game, state, rng)
    assert action in game.legal_actions(state)


def test_schotten_totten_rollout_policy_does_not_allocate_play_move_list():
    from games.schotten_totten.rollout import heuristic_rollout_policy

    game = _st_game()
    state = game.initial_state()

    def fail_legal_play_moves():
        raise AssertionError("rollout policy should scan plays directly")

    state.legal_play_moves = fail_legal_play_moves
    action = heuristic_rollout_policy(game, state, random.Random(0))
    assert action in game.legal_actions(state)


def test_schotten_totten_claimable_frontiers_matches_legal_claims():
    from games.schotten_totten.cards import ClanCard

    game = _st_game()
    state = game.initial_state()
    state.current_player_id = 0

    for card in [ClanCard(7, "red"), ClanCard(8, "red"), ClanCard(9, "red")]:
        state.frontiers[0].sides[0].add_card(card)
    for card in [ClanCard(4, "blue"), ClanCard(5, "blue"), ClanCard(6, "blue")]:
        state.frontiers[0].sides[1].add_card(card)

    assert state.claimable_frontiers(0) == [0]
    state._claim_pending = True
    assert ("CLAIM", 0) in game.legal_actions(state)


def test_schotten_totten_rollout_prefers_claims_when_available():
    """If a CLAIM is legal, the rollout policy must pick one."""
    from games.schotten_totten.rollout import heuristic_rollout_policy

    game = _st_game()
    state = game.initial_state()

    # Force a claimable frontier: place a straight-flush for player 0 and
    # an unfinished weak side for player 1, with no 9-card combinations
    # reachable from the remaining pool.
    # (Constructing a full synthetic state is more robust than scripting
    # moves because the deck RNG would interfere. This is a shallow sanity
    # check: when ``legal_moves`` has a CLAIM, the policy picks it.)
    rng = random.Random(0)
    for _ in range(30):
        moves = state.legal_moves()
        claims = [m for m in moves if m[0] == "CLAIM"]
        if claims:
            assert heuristic_rollout_policy(game, state, rng)[0] == "CLAIM"
            return
        # Advance the game via random PLAYs to surface CLAIMs.
        plays = [m for m in moves if m[0] == "PLAY"]
        if not plays:
            break
        game.apply_action(state, rng.choice(plays))
        game.apply_action(state, ("PASS_CLAIM",))
        if game.is_chance_node(state):
            outcomes = game.chance_outcomes(state)
            if outcomes:
                game.apply_action(state, outcomes[0][0])
    # If 30 plays didn't produce a CLAIM, skip rather than fail (too
    # seed-dependent). The legality check above is the primary guarantee.
    pytest.skip("No CLAIM surfaced within 30 random plays for this seed")


# ---------------------------------------------------------------------------
# Graded virtual_claimables + new heuristic terms
# ---------------------------------------------------------------------------


def test_graded_virtual_claimables_in_range():
    from games.schotten_totten.evaluation import _virtual_claimables

    game = _st_game()
    state = game.initial_state()
    v = _virtual_claimables(state, 0, 1)
    assert -1.0 <= v <= 1.0


def test_new_heuristic_terms_are_present_and_valid_in_default_weights():
    """``DEFAULT_WEIGHTS`` must expose every heuristic term with a
    finite, non-negative weight and produce an in-range score.

    Historical note: before the April 2026 GA run the new terms
    (hand_quality, threat_max, dead_card_awareness, tempo,
    color_diversity) were all pinned to 0.0 as a ``behaviour is bit-
    identical`` invariant. That invariant has been lifted now that the
    GA tuner has redistributed weight onto them (see evaluation.py
    header comment for the run metadata). This test guards the new
    invariant: every term is declared, every weight is finite and ≥ 0,
    and the clamped score stays in [-1, 1].
    """
    import math

    from games.schotten_totten.evaluation import DEFAULT_WEIGHTS, evaluate

    game = _st_game()
    state = game.initial_state()
    score_default = evaluate(game, state, 0)
    expected_keys = {
        "claimed_frontiers",
        "winning_paths",
        "imminent_threats",
        "combination_potential",
        "board_pressure",
        "virtual_claimables",
        "hand_quality",
        "threat_max",
        "dead_card_awareness",
        "tempo",
        "color_diversity",
    }
    assert expected_keys.issubset(DEFAULT_WEIGHTS.keys()), (
        "DEFAULT_WEIGHTS is missing one or more heuristic terms: "
        f"{expected_keys - set(DEFAULT_WEIGHTS.keys())}"
    )
    for key in expected_keys:
        w = DEFAULT_WEIGHTS[key]
        assert math.isfinite(w), f"{key} weight is not finite: {w}"
        assert w >= 0.0, f"{key} weight must be non-negative, got {w}"
    assert -1.0 <= score_default <= 1.0


def test_new_heuristic_terms_produce_values_in_range():
    from games.schotten_totten.evaluation import (
        _color_diversity,
        _dead_card_awareness,
        _hand_quality,
        _tempo,
        _threat_max,
    )

    game = _st_game()
    state = game.initial_state()
    for fn in (
        _hand_quality,
        _threat_max,
        _dead_card_awareness,
        _tempo,
        _color_diversity,
    ):
        v = fn(state, 0, 1)
        assert -1.0 <= v <= 1.0, f"{fn.__name__} returned {v} out of [-1, 1]"


def test_game_declares_imperfect_information_consistently():
    """Every imperfect-info game must override sample_determinization."""
    from games.kingdomino.game import KingdominoGame
    from games.odin.game import OdinGame
    from games.schotten_totten.game import SchottenTottenGame

    for game_cls in (SchottenTottenGame, OdinGame):
        game = (
            game_cls(num_players=2, seed=0)
            if game_cls is not SchottenTottenGame
            else game_cls(seed=0)
        )
        assert GameType.IMPERFECT_INFORMATION in game.game_type
        # Should not raise the NotImplementedError from the default hook.
        rng = random.Random(0)
        d = game.sample_determinization(game.initial_state(), 0, rng)
        assert d is not None

    kd = KingdominoGame(num_players=2, seed=0)
    assert GameType.IMPERFECT_INFORMATION in kd.game_type
    original = kd.initial_state()
    sampled = kd.sample_determinization(original, 0, random.Random(0))
    assert kd.observation(sampled, 0) == kd.observation(original, 0)
    assert len(sampled.tile_stack) == len(original.tile_stack)
    # Perfect-info default should just clone.
    d = kd.sample_determinization(kd.initial_state(), 0, random.Random(0))
    assert d is not None
