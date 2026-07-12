"""
Odin: Game interface implementation.

Wraps the Odin state and rules into the generic Game ABC, making it
compatible with all framework agents and algorithms.

GDL classification:
    SEQUENTIAL | IMPERFECT_INFORMATION | STOCHASTIC | GENERAL_SUM
    (hidden hands + deck shuffle = imperfect info + stochastic;
     score-based ranking = general sum)

Action encoding (3634 total):
    PASS:                       0
    KEEP(card_id):              1 + card_id                      [1, 54]
    PLAY same-color combo:      55 + color*511 + (vmask-1)       [55, 3120]
    PLAY same-value combo (2+): 3121 + (val-1)*57 + cmask_idx   [3121, 3633]

    card_id = (value-1)*6 + color
    vmask   = 9-bit bitmask of which values are in the combo
    cmask   = 6-bit bitmask of which colors are in the combo (≥2 bits set)
"""

from __future__ import annotations

import math
import random as _random
from typing import Any, Callable, Dict, List, Optional, Tuple

from algorithms.constants import heuristic_to_reward
from engine.game import Game, GameType, bucket_outcomes
from games.odin.cards import (
    COLOR_NAMES,
    HAND_SIZE,
    NUM_COLORS,
    NUM_VALUES,
    TOTAL_CARDS,
    Card,
    card_str,
    hand_str,
)
from games.odin.state import Move, OdinState, Phase

# ---------------------------------------------------------------------------
# Action encoding constants
# ---------------------------------------------------------------------------

_PASS_ID = 0
_KEEP_OFFSET = 1                                     # [1, 54]
_PLAY_COLOR_OFFSET = 1 + TOTAL_CARDS                 # 55
_VALUE_MASKS_PER_COLOR = (1 << NUM_VALUES) - 1       # 511
_PLAY_VALUE_OFFSET = (
    _PLAY_COLOR_OFFSET
    + NUM_COLORS * _VALUE_MASKS_PER_COLOR             # 55 + 3066 = 3121
)

_MULTI_COLOR_MASKS: List[int] = sorted(
    m for m in range(1, 1 << NUM_COLORS)
    if bin(m).count("1") >= 2
)
_MULTI_COLOR_MASK_INDEX: Dict[int, int] = {
    m: i for i, m in enumerate(_MULTI_COLOR_MASKS)
}
_MULTI_COLOR_COUNT = len(_MULTI_COLOR_MASKS)         # 57

_NUM_ACTIONS = (
    _PLAY_VALUE_OFFSET
    + NUM_VALUES * _MULTI_COLOR_COUNT                 # 3121 + 513 = 3634
)

_MAX_TABLE_VALUE = 1e9


class OdinGame(Game[OdinState, Move]):
    """Odin: a climbing / shedding card game for 2-6 players.

    Players race to empty their hand or achieve a uniform hand (all same
    color or all same value). Card plays form concatenated multi-digit
    numbers (e.g. 6, 4, 2 → 642) that must beat the table value.
    Lowest cumulative score wins when someone reaches the point limit.
    """

    def __init__(
        self,
        num_players: int = 2,
        point_limit: int = 15,
        seed: Optional[int] = None,
    ) -> None:
        self._num_players = num_players
        self._point_limit = point_limit
        self._seed = seed

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "Odin"

    @property
    def num_players(self) -> int:
        return self._num_players

    @property
    def min_players(self) -> int:
        return 2

    @property
    def max_players(self) -> int:
        return 6

    @property
    def game_type(self) -> GameType:
        return (
            GameType.SEQUENTIAL
            | GameType.IMPERFECT_INFORMATION
            | GameType.STOCHASTIC
            | GameType.GENERAL_SUM
        )

    @property
    def max_game_length(self) -> int:
        return 2000

    # ------------------------------------------------------------------
    # State lifecycle
    # ------------------------------------------------------------------

    def initial_state(self) -> OdinState:
        return OdinState(
            num_players=self._num_players,
            point_limit=self._point_limit,
            seed=self._seed,
        )

    def clone_state(self, state: OdinState) -> OdinState:
        return state.copy()

    def current_player(self, state: OdinState) -> int:
        return state.current_player

    def legal_actions(self, state: OdinState) -> List[Move]:
        return state.legal_moves()

    def legal_actions_rollout(self, state: OdinState) -> List[Move]:
        """Lightweight move generation for MCTS rollout.

        Avoids the expensive ``valid_plays`` combo enumeration by only
        considering single-card plays and PASS. Multi-card combos are
        skipped — this trades rollout fidelity for ~2× more iterations
        at the same time budget, which is net-positive for MCTS.
        """
        if state.phase == Phase.GAME_OVER:
            return []
        if state.phase == Phase.DEALING:
            return []
        if state.phase == Phase.KEEP:
            return [("KEEP", card) for card in state.pending_old_cards]

        hand = state.hands[state.current_player]
        table_count = len(state.table)
        table_value = state.table_value
        moves: List[Move] = []

        if table_count == 0:
            for card in hand:
                moves.append(("PLAY", (card,)))
        elif table_count == 1:
            for card in hand:
                if card[0] > table_value:
                    moves.append(("PLAY", (card,)))

        if table_count > 0 or not moves:
            moves.append(("PASS",))

        return moves

    def default_rollout_policy(
        self,
    ) -> Callable[[Game, OdinState, _random.Random], Move | None]:
        from games.odin.rollout import heuristic_rollout_policy

        return heuristic_rollout_policy

    def apply_action(self, state: OdinState, action: Move) -> Any:
        return state.apply_move(action)

    def undo_action(self, state: OdinState, undo_token: Any) -> None:
        state.undo_move(undo_token)

    def is_terminal(self, state: OdinState) -> bool:
        return state.is_over

    def rewards(self, state: OdinState) -> Dict[int, float]:
        if not state.is_over:
            return {i: 0.0 for i in range(self._num_players)}

        scores = state.scores
        min_score = min(scores)
        max_score = max(scores)
        spread = max_score - min_score if max_score != min_score else 1

        return {
            pid: 1.0 - (scores[pid] - min_score) / spread
            for pid in range(self._num_players)
        }

    def heuristic(self, state: OdinState, player_id: int) -> float:
        from games.odin.evaluation import evaluate
        return evaluate(state, player_id)

    def recommended_progressive_widening(self) -> bool:
        return True

    def recommended_maxn_beam_width(self) -> int:
        return 12

    def search_leaf_rewards(self, state: OdinState) -> Dict[int, float]:
        if state.is_over:
            return self.rewards(state)
        return {
            pid: heuristic_to_reward(self.heuristic_fast(state, pid))
            for pid in range(self.num_players)
        }

    def mcts_rollout_extension(self, state: OdinState, base_depth: int) -> int:
        del base_depth
        if state.phase == Phase.KEEP:
            return 1
        if state.phase == Phase.DEALING:
            return min(4, max(0, state._total_to_deal - state._dealing_index))
        return 0

    def policy_priors(
        self,
        state: OdinState,
        player_id: int,
        actions: List[Move],
    ) -> Dict[Move, float]:
        """Cheap legal-information priors for PUCT root selection.

        Odin's search profiles rely on rollouts for tactical detail, so root
        priors should mainly steer early visits toward efficient shedding and
        preserved hand structure instead of simply preferring high card values.
        """
        if not actions:
            return {}
        from games.odin.policy import policy_prior_scores

        scores = policy_prior_scores(state, player_id, actions)
        total = sum(scores.values())
        return {action: score / total for action, score in scores.items()}

    @staticmethod
    def move_ordering(game: "Game", state: OdinState, actions: List[Move]) -> List[Move]:
        """Order a MaxN beam by shedding value and remaining hand structure."""
        del game
        from games.odin.policy import policy_prior_scores

        scores = policy_prior_scores(state, state.current_player, actions)
        indexed = enumerate(actions)
        return [
            action
            for _, action in sorted(
                indexed,
                key=lambda item: (scores.get(item[1], 0.0), -item[0]),
                reverse=True,
            )
        ]

    # ------------------------------------------------------------------
    # Chance nodes (GDL: random — card deals)
    # ------------------------------------------------------------------

    def is_chance_node(self, state: OdinState) -> bool:
        return state.phase == Phase.DEALING

    def recommended_mcts_truncation(self) -> int:
        """Truncate rollouts after 30 steps + fall back to ``heuristic``.

        Odin's random-to-terminal rollouts can run for dozens of tricks
        before a player hits the point limit, and ``legal_actions_rollout``
        plays only single cards (skipping combo enumeration) for speed —
        which further delays natural endings. Heuristic evaluation is
        already calibrated on the mid-game signal (``_playability_score``,
        ``_score_advantage``, ``_high_cards_score``); 30 steps + heuristic
        gives ~2× MCTS wall-clock speedup without hurting win rate.
        """
        return 30

    def chance_outcomes(self, state: OdinState) -> List:
        deck = state._deal_deck
        n = len(deck)
        if n == 0:
            return []
        prob = 1.0 / n
        return [(("DEAL", card), prob) for card in deck]

    def chance_outcomes_bucketed(self, state: OdinState) -> List:
        """Bucket deal outcomes by card value (ignore color).

        Odin's core mechanic is the combined-value number formed by
        descending-order concatenation of card digits — ``combined_value``
        depends on values only. Color matters strictly through
        ``is_uniform`` (same-color-or-same-value constraint for
        multi-card plays). At a chance node the card is dealt to a
        specific hand; the heuristic's ``_playability_score`` counts how
        many legal plays the hand supports, which is dominated by
        value-driven constraints for typical hands.

        Behaviour: 6 colors × 9 values → up to 9 buckets keyed on value
        (each card is ``(value, color)``). A full 54-card deal-deck
        collapses to 9 buckets (6× reduction); mid-round shrinks
        further.

        Approximation: we lose the signal from *which color* was dealt,
        which affects ``is_uniform``-style play combinations. Empirically
        acceptable because at a chance node the dealt card goes into a
        hand that's also random from the agent's perspective.
        """
        return bucket_outcomes(
            self.chance_outcomes(state),
            key=lambda action: action[1][0],
        )

    # ------------------------------------------------------------------
    # Determinization (GDL: imperfect information → sampled world)
    # ------------------------------------------------------------------

    def sample_determinization(
        self,
        state: OdinState,
        player_id: int,
        rng: Optional[_random.Random] = None,
    ) -> OdinState:
        """Shuffle other players' hands + deal-deck from the public pool."""
        return state.determinize(player_id, rng)

    def belief_model(self, state: OdinState, player_id: int) -> Any:
        from games.odin.belief import OdinBeliefModel

        return OdinBeliefModel(self, state, player_id)

    # ------------------------------------------------------------------
    # Observations (GDL extension — imperfect information)
    # ------------------------------------------------------------------

    def observation(self, state: OdinState, player_id: int) -> Dict:
        """Return player_id's view: own hand + public info.

        Hides opponents' hand contents and discard pile order.
        """
        return {
            "hand": list(state.hands[player_id]),
            "hand_sizes": [len(h) for h in state.hands],
            "scores": list(state.scores),
            "table": list(state.table),
            "table_value": state.table_value,
            "phase": state.phase.value,
            "current_player": state.current_player,
            "consecutive_passes": state.consecutive_passes,
            "pending_old_cards": (
                list(state.pending_old_cards)
                if state.current_player == player_id
                else []
            ),
            "round_num": state.round_num,
            "turn": state.turn,
            "point_limit": state.point_limit,
        }

    def observation_string(self, state: OdinState, player_id: int) -> str:
        """Render state from player_id's perspective (hides other hands)."""
        lines = []
        lines.append(
            f"Round {state.round_num} | Turn {state.turn} | "
            f"Player {state.current_player} | Phase: {state.phase.value}"
        )

        score_parts = [f"P{i}={s}" for i, s in enumerate(state.scores)]
        lines.append(f"Scores: {' '.join(score_parts)} (limit {state.point_limit})")

        if state.table:
            lines.append(
                f"Table [{len(state.table)} cards, "
                f"value={state.table_value}]: {hand_str(state.table)}"
            )
        else:
            lines.append("Table: empty (start of trick)")

        if state.phase == Phase.KEEP and state.current_player == player_id:
            lines.append(f"Pick one to keep: {hand_str(state.pending_old_cards)}")

        lines.append("")

        for pid in range(state.num_players):
            count = len(state.hands[pid])
            marker = " ←" if pid == state.current_player else ""
            if pid == player_id:
                lines.append(f"  P{pid} (You): {count} cards{marker}")
            else:
                lines.append(f"  P{pid}: {count} cards{marker}")

        lines.append("")
        h = hand_str(state.hands[player_id])
        lines.append(f"Your hand: {h}")

        return "\n".join(lines)

    def observation_tensor(
        self, state: OdinState, player_id: int
    ) -> List[float]:
        """Numeric observation for neural network input.

        Layout:
            [0:54]     — own hand: binary card presence
            [54:54+np] — hand sizes (rotated so self is first), / 9
            [+np:]     — scores (rotated), / point_limit
            [+np:]     — table cards: 54 binary
            [+1]       — table count / 10
            [+1]       — log(table_value+1) / 10
            [+2]       — phase one-hot [play_or_pass, keep]
            [+1]       — consecutive passes / num_players
            [+54]      — pending old cards: 54 binary
            [+1]       — round number / 20
        """
        np_ = state.num_players
        t: List[float] = []

        hand_vec = [0.0] * TOTAL_CARDS
        for c in state.hands[player_id]:
            hand_vec[(c[0] - 1) * NUM_COLORS + c[1]] = 1.0
        t.extend(hand_vec)

        for i in range(np_):
            pid = (player_id + i) % np_
            t.append(len(state.hands[pid]) / HAND_SIZE)

        for i in range(np_):
            pid = (player_id + i) % np_
            t.append(state.scores[pid] / max(state.point_limit, 1))

        table_vec = [0.0] * TOTAL_CARDS
        for c in state.table:
            table_vec[(c[0] - 1) * NUM_COLORS + c[1]] = 1.0
        t.extend(table_vec)

        t.append(len(state.table) / 10.0)
        t.append(math.log1p(state.table_value) / 10.0)

        t.append(1.0 if state.phase == Phase.PLAY_OR_PASS else 0.0)
        t.append(1.0 if state.phase == Phase.KEEP else 0.0)

        t.append(state.consecutive_passes / max(np_, 1))

        pending_vec = [0.0] * TOTAL_CARDS
        if state.current_player == player_id:
            for c in state.pending_old_cards:
                pending_vec[(c[0] - 1) * NUM_COLORS + c[1]] = 1.0
        t.extend(pending_vec)

        t.append(state.round_num / 20.0)

        return t

    # ------------------------------------------------------------------
    # Action encoding
    # ------------------------------------------------------------------

    @property
    def num_distinct_actions(self) -> int:
        return _NUM_ACTIONS

    def action_to_int(self, state: OdinState, action: Move) -> int:
        kind = action[0]

        if kind == "PASS":
            return _PASS_ID

        if kind == "KEEP":
            card: Card = action[1]
            card_id = (card[0] - 1) * NUM_COLORS + card[1]
            return _KEEP_OFFSET + card_id

        # PLAY
        combo: Tuple[Card, ...] = action[1]
        if len(combo) == 1:
            c = combo[0]
            value_mask = 1 << (c[0] - 1)
            return _PLAY_COLOR_OFFSET + c[1] * _VALUE_MASKS_PER_COLOR + (value_mask - 1)

        colors = set(c[1] for c in combo)
        if len(colors) == 1:
            color = combo[0][1]
            value_mask = 0
            for c in combo:
                value_mask |= 1 << (c[0] - 1)
            return _PLAY_COLOR_OFFSET + color * _VALUE_MASKS_PER_COLOR + (value_mask - 1)

        # Same value, 2+ cards
        value = combo[0][0]
        color_mask = 0
        for c in combo:
            color_mask |= 1 << c[1]
        mask_idx = _MULTI_COLOR_MASK_INDEX[color_mask]
        return _PLAY_VALUE_OFFSET + (value - 1) * _MULTI_COLOR_COUNT + mask_idx

    def int_to_action(self, state: OdinState, action_int: int) -> Optional[Move]:
        if action_int == _PASS_ID:
            return ("PASS",)

        if action_int < _PLAY_COLOR_OFFSET:
            card_id = action_int - _KEEP_OFFSET
            if card_id < 0 or card_id >= TOTAL_CARDS:
                return None
            value = card_id // NUM_COLORS + 1
            color = card_id % NUM_COLORS
            return ("KEEP", (value, color))

        if action_int < _PLAY_VALUE_OFFSET:
            offset = action_int - _PLAY_COLOR_OFFSET
            color = offset // _VALUE_MASKS_PER_COLOR
            value_mask = (offset % _VALUE_MASKS_PER_COLOR) + 1
            if color >= NUM_COLORS:
                return None
            cards: List[Card] = []
            for v in range(NUM_VALUES):
                if value_mask & (1 << v):
                    cards.append((v + 1, color))
            return ("PLAY", tuple(sorted(cards)))

        if action_int < _NUM_ACTIONS:
            offset = action_int - _PLAY_VALUE_OFFSET
            value = offset // _MULTI_COLOR_COUNT + 1
            mask_idx = offset % _MULTI_COLOR_COUNT
            if value > NUM_VALUES or mask_idx >= len(_MULTI_COLOR_MASKS):
                return None
            color_mask = _MULTI_COLOR_MASKS[mask_idx]
            cards_list: List[Card] = []
            for c in range(NUM_COLORS):
                if color_mask & (1 << c):
                    cards_list.append((value, c))
            return ("PLAY", tuple(sorted(cards_list)))

        return None

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def render_state(self, state: OdinState) -> str:
        lines = []
        phase_label = state.phase.value
        lines.append(
            f"Round {state.round_num} | Turn {state.turn} | "
            f"Player {state.current_player} | Phase: {phase_label}"
        )

        score_parts = [f"P{i}={s}" for i, s in enumerate(state.scores)]
        lines.append(f"Scores: {' '.join(score_parts)} (limit {state.point_limit})")

        if state.table:
            table_str = hand_str(state.table)
            lines.append(
                f"Table [{len(state.table)} cards, value={state.table_value}]: {table_str}"
            )
        else:
            lines.append("Table: empty (start of trick)")

        if state.phase == Phase.KEEP:
            pending_str = hand_str(state.pending_old_cards)
            lines.append(f"Pick one to keep: {pending_str}")

        lines.append("")

        for pid in range(state.num_players):
            count = len(state.hands[pid])
            marker = " ←" if pid == state.current_player else ""
            lines.append(f"  P{pid}: {count} cards{marker}")

        lines.append("")

        pid = state.current_player
        h = hand_str(state.hands[pid])
        lines.append(f"Your hand (P{pid}): {h}")

        return "\n".join(lines)

    def render_action(self, action: Move) -> str:
        if action[0] == "PASS":
            return "Pass"
        elif action[0] == "PLAY":
            cards = action[1]
            cards_str = " ".join(card_str(c) for c in cards)
            return f"Play [{cards_str}]"
        elif action[0] == "KEEP":
            return f"Keep {card_str(action[1])}"
        return str(action)

    def serialize_state(self, state: OdinState) -> str:
        return self.render_state(state)

    def parse_action(self, state: OdinState, text: str) -> Optional[Move]:
        text = text.strip().upper()
        if text == "PASS":
            return ("PASS",)

        if text.startswith("KEEP "):
            parts = text.split()
            if len(parts) == 2:
                token = parts[1]
                val = int(token[:-1])
                color_char = token[-1]
                for i, cn in enumerate(COLOR_NAMES):
                    if cn[0].upper() == color_char:
                        card = (val, i)
                        if card in state.pending_old_cards:
                            return ("KEEP", card)
            return None

        if text.startswith("PLAY "):
            try:
                parts = text.split()[1:]
                cards: List[Card] = []
                for token in parts:
                    val = int(token[:-1])
                    color_char = token[-1]
                    for i, cn in enumerate(COLOR_NAMES):
                        if cn[0].upper() == color_char:
                            cards.append((val, i))
                            break
                combo = tuple(sorted(cards))
                legal = state.legal_moves()
                if ("PLAY", combo) in legal:
                    return ("PLAY", combo)
            except (ValueError, IndexError):
                pass

        return None
