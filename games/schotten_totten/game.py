"""
Schotten Totten: Game interface implementation.

Wraps the Schotten Totten state and rules into the generic Game ABC,
making it compatible with all framework agents and algorithms.

GDL classification:
    SEQUENTIAL | IMPERFECT_INFORMATION | STOCHASTIC | ZERO_SUM
    (hidden hands + deck draw = imperfect info + stochastic)

Action encoding (496 total):
    PLAY: card_id * 9 + frontier_idx  [0, 485]
           card_id = (value-1)*6 + color_idx
    CLAIM: 486 + frontier_idx         [486, 494]
    PASS_CLAIM: 495
"""

from __future__ import annotations

import random as _random
from collections.abc import Callable
from typing import Any

from algorithms.constants import ALPHABETA_DEPTH_BY_GAME, heuristic_to_reward
from engine.game import Game, GameType, bucket_outcomes
from games.schotten_totten.cards import COLORS, NUM_VALUES
from games.schotten_totten.state import (
    HAND_SIZE,
    NUM_FRONTIERS,
    Move,
    SchottenTottenState,
)

_NUM_CARDS = len(COLORS) * NUM_VALUES  # 54
_NUM_PLAY = _NUM_CARDS * NUM_FRONTIERS  # 486
_NUM_CLAIM = NUM_FRONTIERS  # 9
_PASS_CLAIM_ID = _NUM_PLAY + _NUM_CLAIM  # 495
_NUM_ACTIONS = _PASS_CLAIM_ID + 1  # 496

_COLOR_INDEX = {c: i for i, c in enumerate(COLORS)}


class SchottenTottenGame(Game[SchottenTottenState, Move]):
    """Schotten Totten: a 2-player frontier-claiming card game.

    Players compete over 9 frontiers by playing clan cards (value 1-9,
    6 colors). Each frontier is won by the strongest 3-card combination.
    Win by claiming 5 total or 3 adjacent frontiers.
    """

    rules_version = 3
    observation_version = 3
    action_codec_version = 1

    def __init__(self, seed: int | None = None) -> None:
        self._seed = seed

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "Schotten Totten"

    @property
    def num_players(self) -> int:
        return 2

    @property
    def min_players(self) -> int:
        return 2

    @property
    def max_players(self) -> int:
        return 2

    @property
    def game_type(self) -> GameType:
        return (
            GameType.SEQUENTIAL
            | GameType.IMPERFECT_INFORMATION
            | GameType.STOCHASTIC
            | GameType.ZERO_SUM
        )

    @property
    def max_game_length(self) -> int:
        return 300

    def recommended_alphabeta_depth(self) -> int:
        return ALPHABETA_DEPTH_BY_GAME["schotten_totten"]

    # ------------------------------------------------------------------
    # State lifecycle
    # ------------------------------------------------------------------

    def initial_state(self) -> SchottenTottenState:
        return SchottenTottenState(seed=self._seed)

    def clone_state(self, state: SchottenTottenState) -> SchottenTottenState:
        return state.copy()

    def initial_state_for_seed(self, seed: int) -> SchottenTottenState:
        return SchottenTottenState(seed=seed)

    def current_player(self, state: SchottenTottenState) -> int:
        return state.current_player_id

    def legal_actions(self, state: SchottenTottenState) -> list[Move]:
        return state.legal_moves()

    def legal_actions_rollout(self, state: SchottenTottenState) -> list[Move]:
        """Full legal moves (PLAY + CLAIM) for MCTS rollout.

        Historical note: this used to return PLAY-only moves to skip the
        cost of claim detection. That turned out to be catastrophic for
        rollout quality â€” random PLAY-only rollouts never trigger
        terminal states (which require claims), so MCTS received constant
        0.5 rewards and degenerated to near-random. The
        ``heuristic_rollout_policy`` attached via ``default_rollout_policy``
        issues claims greedily, and its cost is fine at rollout scale.
        """
        return state.legal_moves()

    def default_rollout_policy(
        self,
    ) -> Callable[[Game, SchottenTottenState, _random.Random], Move | None] | None:
        """Plug in the Schotten-Totten-specific rollout (see rollout.py).

        GENERIC-CODE RULE: this is the *only* hook the engine consults.
        Returning ``None`` (the default in ``Game``) gives uniform-random
        play, which is what all other games rely on. A per-game override
        must never add new legal actions, change transition rules, or
        expect state fields that aren't part of the public Game ABC.
        """
        from games.schotten_totten.rollout import heuristic_rollout_policy

        return heuristic_rollout_policy

    def apply_action(self, state: SchottenTottenState, action: Move) -> Any:
        return state.apply_move(action)

    def undo_action(self, state: SchottenTottenState, undo_token: Any) -> None:
        state.undo_move(undo_token)

    def is_terminal(self, state: SchottenTottenState) -> bool:
        return state.is_over

    def rewards(self, state: SchottenTottenState) -> dict[int, float]:
        if state.winner == 0:
            return {0: 1.0, 1: 0.0}
        elif state.winner == 1:
            return {0: 0.0, 1: 1.0}
        else:
            return {0: 0.5, 1: 0.5}

    def heuristic(self, state: SchottenTottenState, player_id: int) -> float:
        from games.schotten_totten.evaluation import evaluate

        return evaluate(self, state, player_id)

    def heuristic_fast(self, state: SchottenTottenState, player_id: int) -> float:
        """Lightweight heuristic for tree search (skips _virtual_claimables)."""
        from games.schotten_totten.evaluation import evaluate_fast

        return evaluate_fast(self, state, player_id)

    def search_leaf_rewards(self, state: SchottenTottenState) -> dict[int, float]:
        """Fast zero-sum leaf rewards for truncated search rollouts."""

        if state.is_over:
            return self.rewards(state)
        h0 = self.heuristic_fast(state, 0)
        return {
            0: heuristic_to_reward(h0),
            1: heuristic_to_reward(-h0),
        }

    def mcts_rollout_extension(self, state: SchottenTottenState, base_depth: int) -> int:
        del base_depth
        return 2 if state._claim_pending or state._draw_pending else 0

    def policy_priors(
        self,
        state: SchottenTottenState,
        player_id: int,
        actions: list[Move],
    ) -> dict[Move, float]:
        """Cheap public priors for PUCT root selection.

        The priors intentionally use only legal public information plus
        the acting player's own hand: claims, visible frontier fill,
        visible claim threats, and card/frontier synergy. They must not
        inspect opponent hand contents or deck order.
        """
        if not actions:
            return {}
        from games.schotten_totten.evaluation import _card_synergy, _card_synergy_after_add

        hand = state.hands[player_id]
        opp = 1 - player_id
        scores: dict[Move, float] = {}
        frontiers = state.frontiers
        my_pressure, opp_pressure, my_live, opp_live = state.adjacent_claim_pressure(player_id)

        side_keys = []
        side_synergy = []
        fills = []
        opp_fills = []
        for frontier in frontiers:
            side = frontier.sides[player_id]
            key = side.get_key()
            side_keys.append(key)
            side_synergy.append(_card_synergy(key))
            fills.append(len(side.cards))
            opp_fills.append(len(frontier.sides[opp].cards))

        card_keys = [(card.value, card.color) for card in hand]
        card_flexibility: dict[int, int] = {}
        card_best_delta: dict[int, float] = {}
        for ci, card_key in enumerate(card_keys):
            flexibility = 0
            best_delta = 0.0
            for fi, frontier in enumerate(frontiers):
                if frontier.claimed_by is not None or frontier.sides[player_id].is_full:
                    continue
                delta = _card_synergy_after_add(side_keys[fi], card_key) - side_synergy[fi]
                if delta > 0.0:
                    flexibility += 1
                if delta > best_delta:
                    best_delta = delta
            card_flexibility[ci] = flexibility
            card_best_delta[ci] = best_delta

        for action in actions:
            if action[0] == "CLAIM":
                frontier_idx = action[1]
                scores[action] = 10.0 + 3.0 * my_pressure[frontier_idx]
                continue
            if action[0] == "PASS_CLAIM":
                scores[action] = 0.05
                continue
            _, card_idx, frontier_idx = action
            card = hand[card_idx]
            frontier = state.frontiers[frontier_idx]
            opp_side = frontier.sides[opp]
            fill = fills[frontier_idx]
            card_key = card_keys[card_idx]
            after_synergy = _card_synergy_after_add(side_keys[frontier_idx], card_key)
            delta = max(0.0, after_synergy - side_synergy[frontier_idx])
            flexibility = card_flexibility[card_idx]
            best_delta = card_best_delta[card_idx]

            score = 0.2
            score += 0.35 * (card.value / NUM_VALUES)
            score += 0.4 * fill
            score += 2.0 * delta
            if fill == 2:
                score += 1.4 + 1.2 * after_synergy
            if opp_fills[frontier_idx] == 2:
                score += 1.8 + 1.2 * opp_pressure[frontier_idx]
            score += 1.5 * my_pressure[frontier_idx]
            score += 1.8 * opp_pressure[frontier_idx]
            score += 0.08 * flexibility
            if fill <= 1 and not my_live[frontier_idx] and my_pressure[frontier_idx] <= 0.0:
                score -= 0.35
            if opp_live[frontier_idx] and not my_live[frontier_idx]:
                score += 0.25 * opp_pressure[frontier_idx]
            if best_delta > 0.0 and delta < 0.4 * best_delta and card.value >= 7:
                score -= 0.45
            if best_delta > 0.0 and delta < 0.25 * best_delta and flexibility >= 4:
                score -= 0.20
            if opp_side.is_full and fill < 2 and after_synergy < 0.8:
                score -= 0.55
            scores[action] = max(score, 0.01)
        total = sum(scores.values())
        return {action: score / total for action, score in scores.items()}

    def forced_action(
        self,
        state: SchottenTottenState,
        player_id: int,
        actions: list[Move],
    ) -> Move | None:
        claims = [action for action in actions if action[0] == "CLAIM"]
        if not claims:
            return None

        # With an empty deck and no PLAY action available, PASS_CLAIM cannot
        # create new information or legal plays. Taking a public legal claim is
        # the only progress-making move, so expose it as forced to search and
        # greedy agents that consult the hook.
        has_play = any(action[0] == "PLAY" for action in actions)
        if not has_play and state.deck.is_empty:
            return claims[0]
        return None

    @staticmethod
    def move_ordering(game: Game, state: SchottenTottenState, actions: list[Move]) -> list[Move]:
        """Order moves for better alpha-beta pruning.

        CLAIMs first (immediately decisive), then PLAYs sorted by frontier
        fill-level descending (fuller = closer to claim) and card value
        descending (higher cards make stronger combinations).
        """
        claims = []
        passes = []
        plays = []
        for a in actions:
            if a[0] == "CLAIM":
                claims.append(a)
            elif a[0] == "PASS_CLAIM":
                passes.append(a)
            else:
                plays.append(a)

        if plays:
            pid = state.current_player_id
            hand = state.hands[pid]
            frontiers = state.frontiers

            def play_key(move: Move) -> tuple[int, int]:
                _, ci, fi = move
                card_val = hand[ci].value if ci < len(hand) else 0
                fill = len(frontiers[fi].sides[pid].cards)
                return (-fill, -card_val)

            plays.sort(key=play_key)

        return claims + plays + passes

    # ------------------------------------------------------------------
    # Chance nodes (GDL: random)
    # ------------------------------------------------------------------

    def is_chance_node(self, state: SchottenTottenState) -> bool:
        return not state.is_over and state._draw_pending

    def chance_outcomes(self, state: SchottenTottenState) -> list:
        if not self.is_chance_node(state):
            return []
        deck = state.deck.cards
        n = len(deck)
        if n == 0:
            return []
        prob = 1.0 / n
        return [(("DRAW", card), prob) for card in deck]

    def sample_chance_action(
        self,
        state: SchottenTottenState,
        rng: _random.Random,
    ) -> Move:
        """Sample an exact uniform deck draw without materialising outcomes."""
        deck = state.deck.cards
        if not self.is_chance_node(state) or not deck:
            raise ValueError("Schotten Totten chance node has no deck cards")
        return ("DRAW", rng.choice(deck))

    def chance_outcomes_bucketed(self, state: SchottenTottenState) -> list:
        """Bucket deck draws by card value, keeping color implicit.

        ST's heuristic cares about card *value* for run/straight/flush
        potential and about color only inside ``_card_synergy`` via
        same-color stacking. Since the opponent draws the card (chance
        node fires after the opponent finishes claiming), only the value matters for
        our leaf evaluation of the resulting hand â€” the opponent's hand
        is hidden and the color adds variance we can't exploit.

        Behaviour: 6 colors Ã— 9 values â†’ up to 9 buckets keyed on value.
        Each bucket picks the first card in that value class as its
        representative; probability is the sum over cards-of-that-value
        still in the deck. For a fresh 48-card mid-game deck this is a
        ~5Ã— reduction (48 â†’ â‰¤9 leaves per chance node).
        """
        return bucket_outcomes(
            self.chance_outcomes(state),
            key=lambda action: action[1].value,
        )

    # ------------------------------------------------------------------
    # Determinization (GDL: imperfect information â†’ sampled world)
    # ------------------------------------------------------------------

    def sample_determinization(
        self,
        state: SchottenTottenState,
        player_id: int,
        rng: _random.Random | None = None,
    ) -> SchottenTottenState:
        """Shuffle opponent's hand and the deck from the public pool."""
        return state.determinize(player_id, rng)

    def belief_model(self, state: SchottenTottenState, player_id: int) -> Any:
        from games.schotten_totten.belief import SchottenTottenBeliefModel

        return SchottenTottenBeliefModel(self, state, player_id)

    # ------------------------------------------------------------------
    # Observations (GDL extension â€” imperfect information)
    # ------------------------------------------------------------------

    def observation(self, state: SchottenTottenState, player_id: int) -> dict:
        """Return player_id's view: own hand + public frontier info.

        Hides opponent's hand contents and deck order.
        """
        opp = 1 - player_id
        return {
            "hand": list(state.hands[player_id]),
            "frontiers": [
                {
                    "my_cards": list(f.sides[player_id].cards),
                    "opp_cards": list(f.sides[opp].cards),
                    "claimed_by": f.claimed_by,
                    "first_completed": f.first_completed,
                }
                for f in state.frontiers
            ],
            "deck_size": len(state.deck),
            "opponent_hand_size": len(state.hands[opp]),
            "current_player": state.current_player_id,
            "turn": state.turn,
            "claim_pending": state._claim_pending,
            "draw_owed": state._draw_owed,
        }

    def information_state_key(
        self,
        state: SchottenTottenState,
        player_id: int,
    ) -> tuple[Any, ...]:
        """Compact public key for information-set search.

        This mirrors ``observation`` without allocating nested dict/list
        structures and without encoding opponent hand contents or deck order.
        Own-hand order is intentionally preserved because PLAY actions use
        hand indexes.
        """

        opp = 1 - player_id

        def card_id(card: Any) -> int:
            return int((card.value - 1) * len(COLORS) + _COLOR_INDEX[card.color])

        hand_key = tuple(card_id(card) for card in state.hands[player_id])
        frontier_key = tuple(
            (
                tuple(card_id(card) for card in frontier.sides[player_id].cards),
                tuple(card_id(card) for card in frontier.sides[opp].cards),
                -1 if frontier.claimed_by is None else frontier.claimed_by,
                frontier.first_completed,
            )
            for frontier in state.frontiers
        )
        return (
            hand_key,
            frontier_key,
            len(state.deck),
            len(state.hands[opp]),
            state.current_player_id,
            state.turn,
            state._claim_pending,
            state._draw_pending,
            state._draw_player,
            state._draw_owed,
            -1 if state.winner is None else state.winner,
        )

    def observation_string(self, state: SchottenTottenState, player_id: int) -> str:
        """Render state from player_id's perspective (hides opponent hand)."""
        opp = 1 - player_id
        lines = []
        lines.append(f"Turn {state.turn} | Player {state.current_player_id}'s move")
        lines.append(f"Deck: {len(state.deck)} cards remaining")
        lines.append("")

        for f in state.frontiers:
            claim = f"  â†’P{f.claimed_by}" if f.claimed_by is not None else ""
            p_me = " ".join(repr(c) for c in f.sides[player_id].cards) or "---"
            p_opp = " ".join(repr(c) for c in f.sides[opp].cards) or "---"
            lines.append(f"  F{f.index}: [You: {p_me}] vs [Opp: {p_opp}]{claim}")

        lines.append("")
        hand_str = " ".join(repr(c) for c in state.hands[player_id])
        lines.append(f"Your hand: {hand_str}")
        lines.append(f"Opponent hand: {len(state.hands[opp])} cards")

        for p in (0, 1):
            claimed = [f.index for f in state.frontiers if f.claimed_by == p]
            tag = "(You)" if p == player_id else "(Opp)"
            lines.append(f"P{p} {tag} claimed: {claimed}")

        return "\n".join(lines)

    def observation_tensor(self, state: SchottenTottenState, player_id: int) -> list[float]:
        """Numeric observation encoding for neural network input.

        Layout (1082 floats, observation version 2):
            [0:54]      â€” own hand: binary card presence
            [54:1026]   â€” 9 frontiers Ã— 2 sides Ã— 54 card indicators
            [1026:1053] â€” 9 frontiers Ã— 3 claim one-hot (unclaimed/mine/opp)
            [1053]      â€” deck size / 54
            [1054]      â€” opponent hand size / 6
        """
        opp = 1 - player_id
        t: list[float] = []

        hand_vec = [0.0] * _NUM_CARDS
        for c in state.hands[player_id]:
            hand_vec[(c.value - 1) * len(COLORS) + _COLOR_INDEX[c.color]] = 1.0
        t.extend(hand_vec)

        for f in state.frontiers:
            for side_pid in (player_id, opp):
                card_vec = [0.0] * _NUM_CARDS
                for c in f.sides[side_pid].cards:
                    card_vec[(c.value - 1) * len(COLORS) + _COLOR_INDEX[c.color]] = 1.0
                t.extend(card_vec)

            if f.claimed_by is None:
                t.extend([1.0, 0.0, 0.0])
            elif f.claimed_by == player_id:
                t.extend([0.0, 1.0, 0.0])
            else:
                t.extend([0.0, 0.0, 1.0])

        for frontier in state.frontiers:
            t.extend(
                [
                    float(frontier.first_completed is None),
                    float(frontier.first_completed == player_id),
                    float(frontier.first_completed == opp),
                ]
            )
        t.append(len(state.deck) / 54.0)
        t.append(len(state.hands[opp]) / max(HAND_SIZE, 1))

        return t

    # ------------------------------------------------------------------
    # Action encoding (for RL / neural network agents)
    # ------------------------------------------------------------------

    @property
    def num_distinct_actions(self) -> int:
        return _NUM_ACTIONS

    def action_to_int(self, state: SchottenTottenState, action: Move) -> int:
        if action[0] == "PLAY":
            _, ci, fi = action
            card = state.hands[state.current_player_id][ci]
            card_id = (card.value - 1) * len(COLORS) + _COLOR_INDEX[card.color]
            return int(card_id * NUM_FRONTIERS + fi)
        if action[0] == "CLAIM":
            return int(_NUM_PLAY + action[1])
        if action[0] == "PASS_CLAIM":
            return _PASS_CLAIM_ID
        raise ValueError(f"Cannot encode Schotten Totten action: {action!r}")

    def int_to_action(self, state: SchottenTottenState, action_int: int) -> Move | None:
        if action_int < _NUM_PLAY:
            card_id = action_int // NUM_FRONTIERS
            fi = action_int % NUM_FRONTIERS
            value = card_id // len(COLORS) + 1
            color = COLORS[card_id % len(COLORS)]
            hand = state.hands[state.current_player_id]
            for ci, c in enumerate(hand):
                if c.value == value and c.color == color:
                    return ("PLAY", ci, fi)
            return None
        elif action_int < _NUM_ACTIONS:
            if action_int < _PASS_CLAIM_ID:
                return ("CLAIM", action_int - _NUM_PLAY)
            return ("PASS_CLAIM",)
        return None

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def render_state(self, state: SchottenTottenState) -> str:
        lines = []
        lines.append(f"Turn {state.turn} | Player {state.current_player_id}'s move")
        lines.append(f"Deck: {len(state.deck)} cards remaining")
        lines.append("")

        for f in state.frontiers:
            claim = f"  â†’P{f.claimed_by}" if f.claimed_by is not None else ""
            p0 = " ".join(repr(c) for c in f.sides[0].cards) or "---"
            p1 = " ".join(repr(c) for c in f.sides[1].cards) or "---"
            lines.append(f"  F{f.index}: [{p0}] vs [{p1}]{claim}")

        lines.append("")
        pid = state.current_player_id
        hand_str = " ".join(repr(c) for c in state.hands[pid])
        lines.append(f"Your hand (P{pid}): {hand_str}")

        for p in (0, 1):
            claimed = [f.index for f in state.frontiers if f.claimed_by == p]
            lines.append(f"P{p} claimed: {claimed}")

        return "\n".join(lines)

    def render_action(self, action: Move) -> str:
        if action[0] == "PLAY":
            _, ci, fi = action
            return f"Play card {ci} on frontier {fi}"
        elif action[0] == "CLAIM":
            _, fi = action
            return f"Claim frontier {fi}"
        elif action[0] == "PASS_CLAIM":
            return "Finish claim phase"
        return str(action)

    def serialize_state(self, state: SchottenTottenState) -> str:
        return self.render_state(state)

    def parse_action(self, state: SchottenTottenState, text: str) -> Move | None:
        text = text.strip().upper()
        parts = text.split()
        try:
            if parts[0] == "PLAY" and len(parts) >= 3:
                return ("PLAY", int(parts[1]), int(parts[2]))
            if parts[0] == "CLAIM" and len(parts) >= 2:
                return ("CLAIM", int(parts[1]))
            if parts[0] in ("PASS_CLAIM", "PASS", "DONE"):
                return ("PASS_CLAIM",)
        except (ValueError, IndexError):
            pass
        return None
