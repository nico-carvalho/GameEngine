"""
Cross-game consistency tests.

Verify that all three games work uniformly through the framework
interfaces — same agents, same Environment, same tournament runner,
and the GDL-aligned extensions (game_type, observations, action encoding,
chance nodes).
"""

import random as rng

import pytest

from agents.heuristic_agent import HeuristicAgent
from agents.random_agent import RandomAgent
from engine.environment import Environment
from engine.game import GameType
from games.four_in_a_row.game import FourInARowGame
from games.kingdomino.game import KingdominoGame
from games.odin.game import OdinGame
from games.schotten_totten.game import SchottenTottenGame

ALL_GAMES = [
    ("four_in_a_row", FourInARowGame, {"seed": 42}, 2),
    ("schotten_totten", SchottenTottenGame, {"seed": 42}, 2),
    ("kingdomino", KingdominoGame, {"num_players": 2, "seed": 42}, 2),
    ("odin", OdinGame, {"num_players": 2, "point_limit": 10, "seed": 42}, 2),
]


def _resolve_chance(game, state, r):
    """Auto-resolve any pending chance nodes with the given RNG."""
    while game.is_chance_node(state) and not game.is_terminal(state):
        outcomes = game.chance_outcomes(state)
        action = outcomes[r.randrange(len(outcomes))][0]
        game.apply_action(state, action)


class TestCrossGameRandom:
    """Every game should complete with random agents."""

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_random_game_completes(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        agents = [RandomAgent(seed=i) for i in range(np)]
        env = Environment(game, agents, max_turns=10000, chance_seed=42)
        result = env.run()
        assert result.num_turns > 0
        assert len(result.rewards) == np


class TestCrossGameHeuristic:
    """Every game should work with the heuristic agent."""

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_heuristic_agent_legal(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        state = game.initial_state()
        agent = HeuristicAgent()
        action = agent.select_action(game, state)
        assert action in game.legal_actions(state)


class TestGameTypeMetadata:
    """Validate game_type flags and metadata properties."""

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_game_type_has_sequential(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        assert GameType.SEQUENTIAL in game.game_type

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_min_max_players(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        assert game.min_players >= 2
        assert game.max_players >= game.min_players
        assert game.min_players <= np <= game.max_players

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_max_game_length_positive(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        assert game.max_game_length > 0


class TestChanceNodes:
    """Chance node interface must work correctly for all games."""

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_initial_state_not_chance(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        state = game.initial_state()
        assert not game.is_chance_node(state)

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_chance_outcomes_are_valid(self, name, cls, kwargs, np):
        """Play until a chance node appears, then verify outcomes."""
        game = cls(**kwargs)
        state = game.initial_state()
        if GameType.DETERMINISTIC in game.game_type:
            assert not game.is_chance_node(state)
            assert game.chance_outcomes(state) == []
            return

        r = rng.Random(99)
        found_chance = False
        for _ in range(200):
            if game.is_terminal(state):
                break
            if game.is_chance_node(state):
                outcomes = game.chance_outcomes(state)
                assert len(outcomes) > 0
                total_prob = sum(p for _, p in outcomes)
                assert abs(total_prob - 1.0) < 1e-6
                found_chance = True
                _resolve_chance(game, state, r)
                continue
            actions = game.legal_actions(state)
            if not actions:
                break
            game.apply_action(state, r.choice(actions))
        # Stochastic games should expose explicit chance nodes.
        assert found_chance, f"{name} should have chance nodes"

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_chance_node_no_legal_actions(self, name, cls, kwargs, np):
        """At a chance node, legal_actions() should return empty."""
        game = cls(**kwargs)
        state = game.initial_state()
        if GameType.DETERMINISTIC in game.game_type:
            assert not game.is_chance_node(state)
            assert game.legal_actions(state)
            return

        r = rng.Random(99)
        for _ in range(200):
            if game.is_terminal(state):
                break
            if game.is_chance_node(state):
                assert game.legal_actions(state) == []
                _resolve_chance(game, state, r)
                continue
            actions = game.legal_actions(state)
            if not actions:
                break
            game.apply_action(state, r.choice(actions))


class TestObservations:
    """observation, observation_string, observation_tensor for all games."""

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_observation_returns_something(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        state = game.initial_state()
        for pid in range(np):
            obs = game.observation(state, pid)
            assert obs is not None

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_observation_string_non_empty(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        state = game.initial_state()
        for pid in range(np):
            s = game.observation_string(state, pid)
            assert isinstance(s, str)
            assert len(s) > 0

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_observation_tensor_is_float_list(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        state = game.initial_state()
        for pid in range(np):
            tensor = game.observation_tensor(state, pid)
            assert isinstance(tensor, list)
            assert len(tensor) > 0
            assert all(isinstance(x, float) for x in tensor)

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_observation_tensor_consistent_length(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        state = game.initial_state()
        lengths = set()
        for pid in range(np):
            lengths.add(len(game.observation_tensor(state, pid)))
        assert len(lengths) == 1

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_observation_tensor_stable(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        state = game.initial_state()
        t1 = game.observation_tensor(state, 0)
        t2 = game.observation_tensor(state, 0)
        assert t1 == t2

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_observation_tensor_changes_after_action(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        state = game.initial_state()
        pid = game.current_player(state)
        t_before = game.observation_tensor(state, pid)
        actions = game.legal_actions(state)
        game.apply_action(state, actions[0])
        r = rng.Random(42)
        _resolve_chance(game, state, r)
        t_after = game.observation_tensor(state, pid)
        assert t_before != t_after


class TestObservationHidesInfo:
    """For imperfect-information games, observations must hide secret data."""

    def test_schotten_totten_hides_opponent_hand(self):
        game = SchottenTottenGame(seed=42)
        state = game.initial_state()
        obs_p0 = game.observation(state, 0)
        obs_p1 = game.observation(state, 1)
        assert "hand" in obs_p0
        assert obs_p0["hand"] != obs_p1["hand"]
        assert obs_p0["opponent_hand_size"] == len(state.hands[1])
        assert obs_p1["opponent_hand_size"] == len(state.hands[0])

    def test_odin_hides_opponent_hand(self):
        game = OdinGame(num_players=2, seed=42)
        state = game.initial_state()
        obs_p0 = game.observation(state, 0)
        obs_p1 = game.observation(state, 1)
        assert obs_p0["hand"] != obs_p1["hand"]
        assert obs_p0["hand_sizes"] == obs_p1["hand_sizes"]


class TestActionEncoding:
    """action_to_int / int_to_action roundtrip tests."""

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_num_distinct_actions_positive(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        assert game.num_distinct_actions > 0

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_action_to_int_in_range(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        state = game.initial_state()
        for action in game.legal_actions(state):
            action_int = game.action_to_int(state, action)
            assert 0 <= action_int < game.num_distinct_actions

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_action_roundtrip(self, name, cls, kwargs, np):
        """action -> int -> action should return the same legal action."""
        game = cls(**kwargs)
        state = game.initial_state()
        for action in game.legal_actions(state):
            action_int = game.action_to_int(state, action)
            recovered = game.int_to_action(state, action_int)
            assert recovered == action, (
                f"Roundtrip failed: {action} -> {action_int} -> {recovered}"
            )

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_action_ints_unique(self, name, cls, kwargs, np):
        """Different legal actions must map to different integers."""
        game = cls(**kwargs)
        state = game.initial_state()
        actions = game.legal_actions(state)
        ints = [game.action_to_int(state, a) for a in actions]
        assert len(set(ints)) == len(ints), "Duplicate action integers"


class TestLegalActionsMask:
    """legal_actions_mask must be consistent with legal_actions."""

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_mask_length(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        state = game.initial_state()
        mask = game.legal_actions_mask(state)
        assert len(mask) == game.num_distinct_actions

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_mask_matches_legal_actions(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        state = game.initial_state()
        mask = game.legal_actions_mask(state)
        actions = game.legal_actions(state)
        legal_ints = set(game.action_to_int(state, a) for a in actions)
        for i, m in enumerate(mask):
            if m == 1:
                assert i in legal_ints, f"Mask says {i} is legal but it's not"
            else:
                assert i not in legal_ints, f"Mask says {i} is illegal but it is"

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_mask_sum_equals_action_count(self, name, cls, kwargs, np):
        game = cls(**kwargs)
        state = game.initial_state()
        mask = game.legal_actions_mask(state)
        actions = game.legal_actions(state)
        assert sum(mask) == len(actions)


class TestActionEncodingMultiStep:
    """Test action encoding across multiple game steps."""

    @pytest.mark.parametrize("name,cls,kwargs,np", ALL_GAMES, ids=[g[0] for g in ALL_GAMES])
    def test_encoding_across_10_steps(self, name, cls, kwargs, np):
        """Run 10 player steps, verify action encoding at each step."""
        game = cls(**kwargs)
        state = game.initial_state()
        rng_local = rng.Random(99)
        player_steps = 0
        for _ in range(100):
            if game.is_terminal(state) or player_steps >= 10:
                break
            if game.is_chance_node(state):
                _resolve_chance(game, state, rng_local)
                continue
            actions = game.legal_actions(state)
            if not actions:
                break
            for a in actions:
                ai = game.action_to_int(state, a)
                assert 0 <= ai < game.num_distinct_actions
                recovered = game.int_to_action(state, ai)
                assert recovered == a
            action = rng_local.choice(actions)
            game.apply_action(state, action)
            player_steps += 1
