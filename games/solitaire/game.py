"""Klondike solitaire game interface."""

from __future__ import annotations

import random as _random
from functools import lru_cache
from typing import Any, Callable

from algorithms.constants import heuristic_to_reward
from engine.game import Game, GameType
from games.solitaire.cards import DECK_SIZE, SUITS, Card, full_deck
from games.solitaire.evaluation import (
    evaluate,
    evaluate_fast,
    evaluate_non_terminal,
    repeat_penalty_for_counts,
)
from games.solitaire.state import (
    DRAW_COUNT,
    INITIAL_TABLEAU_HIDDEN_CARDS,
    NUM_TABLEAU_COLUMNS,
    POSITION_REPEAT_LOSS_THRESHOLD,
    SolitaireAction,
    SolitaireState,
    TableauCard,
    UndoToken,
)
from games.solitaire.strategy import (
    DIRECT_FOUNDATION_ACTIONS,
    SETUP_ACTIONS,
    STOCK_FLOW_ACTIONS,
    adjusted_action_score,
)

_DRAW_SLOT = 0
_RESET_STOCK_SLOT = 1
_WASTE_TO_FOUNDATION_BASE = 2
_TABLEAU_TO_FOUNDATION_BASE = _WASTE_TO_FOUNDATION_BASE + len(SUITS)
_WASTE_TO_TABLEAU_BASE = _TABLEAU_TO_FOUNDATION_BASE + NUM_TABLEAU_COLUMNS
_FOUNDATION_TO_TABLEAU_BASE = _WASTE_TO_TABLEAU_BASE + NUM_TABLEAU_COLUMNS
_FOUNDATION_TO_TABLEAU_SLOTS = len(SUITS) * NUM_TABLEAU_COLUMNS
_TABLEAU_TO_TABLEAU_BASE = _FOUNDATION_TO_TABLEAU_BASE + _FOUNDATION_TO_TABLEAU_SLOTS
_MAX_MOVE_COUNT = 13
_TABLEAU_TO_TABLEAU_SLOTS = NUM_TABLEAU_COLUMNS * NUM_TABLEAU_COLUMNS * _MAX_MOVE_COUNT
_NUM_ACTIONS = _TABLEAU_TO_TABLEAU_BASE + _TABLEAU_TO_TABLEAU_SLOTS
_DIRECT_FOUNDATION_ACTIONS = DIRECT_FOUNDATION_ACTIONS
_STOCK_FLOW_ACTIONS = STOCK_FLOW_ACTIONS
_SETUP_ACTIONS = SETUP_ACTIONS
_BLOCKED_TABLEAU_TARGET = object()
_ACTION_INFO_DIRECT = 0
_ACTION_INFO_REVEALS_HIDDEN = 1
_ACTION_INFO_CREATES_EMPTY = 2
_ActionScoreInfo = tuple[bool, bool, bool]


class SolitaireGame(Game[SolitaireState, SolitaireAction]):
    """Single-player Klondike solitaire.

    The tableau builds downward with alternating colors. Foundations build by
    suit from Ace to King, matching the rule that aces start the four families.
    Initial deal is seeded and reproducible.
    """

    HEURISTIC_RANGE = (-1.0, 1.0)

    def __init__(self, seed: int | None = None) -> None:
        self._seed = seed

    @property
    def name(self) -> str:
        return "Solitaire"

    @property
    def num_players(self) -> int:
        return 1

    @property
    def min_players(self) -> int:
        return 1

    @property
    def max_players(self) -> int:
        return 1

    @property
    def game_type(self) -> GameType:
        return (
            GameType.SEQUENTIAL
            | GameType.IMPERFECT_INFORMATION
            | GameType.STOCHASTIC
            | GameType.COOPERATIVE
        )

    @property
    def max_game_length(self) -> int:
        return 1000

    @property
    def requires_chance_seed_for_reproducibility(self) -> bool:
        return False

    def recommended_alphabeta_depth(self) -> int:
        return 2

    def recommended_mcts_truncation(self) -> int:
        return 25

    @property
    def num_distinct_actions(self) -> int:
        return _NUM_ACTIONS

    def initial_state(self) -> SolitaireState:
        return SolitaireState.new_game(seed=self._seed)

    def clone_state(self, state: SolitaireState) -> SolitaireState:
        return state.copy()

    def current_player(self, state: SolitaireState) -> int:
        return 0

    def legal_actions(self, state: SolitaireState) -> list[SolitaireAction]:
        if state.is_won or state.is_lost or state.turn >= self.max_game_length:
            return []
        return self._legal_actions_no_terminal_check(state)

    def legal_actions_rollout(self, state: SolitaireState) -> list[SolitaireAction]:
        return self.legal_actions(state)

    def default_rollout_policy(
        self,
    ) -> Callable[[Game, SolitaireState, _random.Random], SolitaireAction | None]:
        from games.solitaire.rollout import heuristic_rollout_policy

        return heuristic_rollout_policy

    def apply_action(
        self,
        state: SolitaireState,
        action: SolitaireAction,
    ) -> UndoToken:
        if not self._is_legal_action(state, action):
            raise ValueError(f"Illegal solitaire action: {action!r}")
        undo = self._snapshot_undo(state)
        self._apply_action_mutation(state, action)
        state.invalidate_key_caches()
        state.turn += 1
        if state.turn >= self.max_game_length and not state.is_won:
            state.lost_reason = "max_turns_exceeded"
            state.invalidate_history_key_cache()
        elif not state.is_won:
            undo.recorded_position = state.record_current_position()
        return undo

    def _snapshot_undo(self, state: SolitaireState) -> UndoToken:
        return UndoToken(
            tableau=[col[:] for col in state.tableau],
            stock=state.stock[:],
            waste=state.waste[:],
            foundations={suit: pile[:] for suit, pile in state.foundations.items()},
            turn=state.turn,
            stock_order_known=state.stock_order_known,
            lost_reason=state.lost_reason,
            position_key_cache=state._position_key_cache,
            public_position_key_cache=state._public_position_key_cache,
            canonical_public_key_cache=state._canonical_public_key_cache,
            exact_state_key_cache=state._exact_state_key_cache,
            progress_signatures_cache=state._progress_signatures_cache,
        )

    def _apply_action_without_recording(
        self,
        state: SolitaireState,
        action: SolitaireAction,
    ) -> UndoToken:
        undo = self._snapshot_undo(state)
        self._apply_action_mutation(state, action)
        state.invalidate_key_caches()
        state.turn += 1
        if state.turn >= self.max_game_length and not state.is_won:
            state.lost_reason = "max_turns_exceeded"
            state.invalidate_history_key_cache()
        return undo

    def apply_action_no_undo(
        self,
        state: SolitaireState,
        action: SolitaireAction,
    ) -> None:
        if not self._is_legal_action(state, action):
            raise ValueError(f"Illegal solitaire action: {action!r}")
        self._apply_action_mutation(state, action)
        state.invalidate_key_caches()
        state.turn += 1
        if state.turn >= self.max_game_length and not state.is_won:
            state.lost_reason = "max_turns_exceeded"
            state.invalidate_history_key_cache()
        elif not state.is_won:
            state.record_current_position()

    def _apply_action_mutation(
        self,
        state: SolitaireState,
        action: SolitaireAction,
    ) -> None:
        if action.kind == "DRAW_STOCK":
            for _ in range(min(DRAW_COUNT, len(state.stock))):
                state.waste.append(state.stock.pop())
        elif action.kind == "RESET_STOCK":
            state.stock = list(reversed(state.waste))
            state.waste = []
            state.stock_order_known = True
        elif action.kind == "WASTE_TO_FOUNDATION":
            card = state.waste.pop()
            state.foundations[card.suit].append(card)
        elif action.kind == "TABLEAU_TO_FOUNDATION":
            card = state.tableau[action.source_col].pop().card
            state.foundations[card.suit].append(card)
            self._flip_exposed_top(state, action.source_col)
        elif action.kind == "WASTE_TO_TABLEAU":
            card = state.waste.pop()
            state.tableau[action.target_col].append(TableauCard(card, True))
        elif action.kind == "FOUNDATION_TO_TABLEAU":
            suit = SUITS[action.source_col]
            card = state.foundations[suit].pop()
            state.tableau[action.target_col].append(TableauCard(card, True))
        elif action.kind == "TABLEAU_TO_TABLEAU":
            src = state.tableau[action.source_col]
            moving = src[-action.count :]
            del src[-action.count :]
            state.tableau[action.target_col].extend(moving)
            self._flip_exposed_top(state, action.source_col)
        else:  # pragma: no cover - guarded by legal action check
            raise ValueError(f"Unknown solitaire action kind: {action.kind!r}")

    def undo_action(self, state: SolitaireState, undo_token: UndoToken) -> None:
        previous = undo_token
        state.tableau = [col[:] for col in previous.tableau]
        state.stock = previous.stock[:]
        state.waste = previous.waste[:]
        state.foundations = {suit: pile[:] for suit, pile in previous.foundations.items()}
        state.turn = previous.turn
        state.stock_order_known = previous.stock_order_known
        state.lost_reason = previous.lost_reason
        if previous.recorded_position is not None:
            key, count, public_key, public_count = previous.recorded_position
            if count <= 0:
                state.seen_positions.pop(key, None)
            else:
                state.seen_positions[key] = count
            if public_count <= 0:
                state.seen_public_positions.pop(public_key, None)
            else:
                state.seen_public_positions[public_key] = public_count
        state._position_key_cache = previous.position_key_cache
        state._public_position_key_cache = previous.public_position_key_cache
        state._canonical_public_key_cache = previous.canonical_public_key_cache
        state._exact_state_key_cache = previous.exact_state_key_cache
        state._progress_signatures_cache = previous.progress_signatures_cache

    def is_terminal(self, state: SolitaireState) -> bool:
        return (
            state.is_won
            or state.is_lost
            or state.turn >= self.max_game_length
            or not self._has_legal_actions_no_terminal_check(state)
        )

    def rewards(self, state: SolitaireState) -> dict[int, float]:
        return {0: 1.0 if state.is_won else 0.0}

    def terminal_reason(self, state: SolitaireState) -> str | None:
        if not self.is_terminal(state):
            return None
        if state.is_won:
            return "win"
        if state.lost_reason:
            return state.lost_reason
        if not self._has_legal_actions_no_terminal_check(state):
            return "no_legal_actions"
        if state.turn >= self.max_game_length:
            return "max_game_length"
        return "terminal_loss"

    def state_metrics(self, state: SolitaireState) -> dict[str, Any]:
        key, public_key = state.position_keys()
        return {
            "foundation_count": state.foundation_count,
            "face_up_tableau_count": state.face_up_tableau_count,
            "face_down_tableau_count": state.face_down_tableau_count,
            "turn": state.turn,
            "seen_position_count": state.seen_positions.get(key, 0),
            "seen_public_position_count": state.seen_public_positions.get(public_key, 0),
        }

    def heuristic(self, state: SolitaireState, player_id: int) -> float:
        return evaluate(self, state, player_id)

    def heuristic_fast(self, state: SolitaireState, player_id: int) -> float:
        return evaluate_fast(self, state, player_id)

    def heuristic_agent_value(
        self,
        state: SolitaireState,
        player_id: int,
        evaluator: Any | None = None,
    ) -> float:
        if self.is_terminal(state):
            return self.terminal_utility(state, player_id)
        if evaluator is not None:
            weights = getattr(evaluator, "_heuristic_weights", None)
            game_key = getattr(evaluator, "_heuristic_game_key", None)
            if game_key == "solitaire" and isinstance(weights, dict):
                return evaluate_non_terminal(self, state, player_id, weights=weights)
            return evaluator(self, state, player_id)
        return evaluate_non_terminal(self, state, player_id)

    def heuristic_action_score(
        self,
        state: SolitaireState,
        player_id: int,
        action: SolitaireAction,
        evaluator: Any | None,
        action_context: Any,
    ) -> float | None:
        weights = None
        if evaluator is not None:
            game_key = getattr(evaluator, "_heuristic_game_key", None)
            evaluator_weights = getattr(evaluator, "_heuristic_weights", None)
            if game_key != "solitaire" or not isinstance(evaluator_weights, dict):
                return None
            weights = evaluator_weights
        if not isinstance(action_context, dict):
            return None
        before_progress = action_context.get("before_progress")
        action_info = action_context.get("action_info", {})
        info = action_info.get(action)
        if not isinstance(before_progress, set) or not isinstance(info, tuple) or len(info) != 3:
            return None

        undo = self._apply_action_without_recording(state, action)
        try:
            is_won = state.is_won
            _, _, exact_after, public_after, repeat_loss = self._candidate_repeat_counts(
                state, is_won=is_won
            )
            value_after_action = self._candidate_value_after_unrecorded_action(
                state,
                player_id,
                weights=weights,
                is_won=is_won,
                exact_after=exact_after,
                public_after=public_after,
                repeat_loss=repeat_loss,
            )
            repeated = exact_after > 1 or public_after > 1
            unlocked_progress: frozenset[tuple] = frozenset()
            direct = info[_ACTION_INFO_DIRECT]
            if (
                not direct
                and action.kind in _SETUP_ACTIONS
                and not state.is_lost
                and not repeat_loss
            ):
                after_progress = self._immediate_progress_signatures(state)
                ignored = self._ignored_inverse_progress_signature(state, action)
                if ignored is not None:
                    after_progress.discard(ignored)
                unlocked_progress = frozenset(after_progress - before_progress)
            return self._score_action_heuristic(
                value_after_action,
                action,
                repeated=repeated,
                unlocked_progress=unlocked_progress,
                info=info,
            )
        finally:
            self.undo_action(state, undo)

    def _candidate_repeat_counts(
        self,
        state: SolitaireState,
        *,
        is_won: bool,
    ) -> tuple[int, int, int, int, bool]:
        key, public_key = state.position_keys()
        exact_before = state.seen_positions.get(key, 0)
        public_before = state.seen_public_positions.get(public_key, 0)
        should_record = not is_won and state.turn < self.max_game_length
        if not should_record:
            return exact_before, public_before, exact_before, public_before, False
        exact_after = exact_before + 1
        public_after = public_before + 1
        repeat_loss = exact_after >= POSITION_REPEAT_LOSS_THRESHOLD and state.lost_reason is None
        return exact_before, public_before, exact_after, public_after, repeat_loss

    def _candidate_value_after_unrecorded_action(
        self,
        state: SolitaireState,
        player_id: int,
        *,
        weights: dict[str, float] | None,
        is_won: bool,
        exact_after: int,
        public_after: int,
        repeat_loss: bool,
    ) -> float:
        if is_won:
            return 1.0
        if state.is_lost or repeat_loss or state.turn >= self.max_game_length:
            return -1.0
        if not self._has_legal_actions_no_terminal_check(state):
            return -1.0
        value = evaluate_non_terminal(
            self,
            state,
            player_id,
            weights=weights,
            apply_repeat_penalty=False,
        )
        value -= repeat_penalty_for_counts(exact_after, public_after)
        return max(-1.0, min(1.0, value))

    def action_heuristic(
        self,
        state: SolitaireState,
        player_id: int,
        action: SolitaireAction,
        value_after_action: float,
    ) -> float:
        before_progress = self._immediate_progress_signatures(state)
        direct = self._is_direct_agent_progress(state, action)
        repeated, unlocked_progress = self._agent_action_effects(
            state,
            action,
            before_progress,
            direct,
        )
        info = self._action_score_info(state, action, direct=direct)
        return self._score_action_heuristic(
            value_after_action,
            action,
            repeated=repeated,
            unlocked_progress=unlocked_progress,
            info=info,
        )

    def action_heuristic_context(
        self,
        state: SolitaireState,
        player_id: int,
        actions: list[SolitaireAction],
    ) -> dict[str, Any] | None:
        before_progress = self._immediate_progress_signatures(state)
        return {
            "before_progress": before_progress,
            "action_info": {action: self._action_score_info(state, action) for action in actions},
        }

    def action_heuristic_from_context(
        self,
        state_after_action: SolitaireState,
        player_id: int,
        action: SolitaireAction,
        value_after_action: float,
        context: Any,
    ) -> float | None:
        if not isinstance(context, dict):
            return None
        before_progress = context.get("before_progress")
        action_info = context.get("action_info", {})
        info = action_info.get(action)
        if not isinstance(before_progress, set) or not isinstance(info, tuple) or len(info) != 3:
            return None
        key, public_key = state_after_action.position_keys()
        repeated = (
            state_after_action.seen_positions.get(key, 0) > 1
            or state_after_action.seen_public_positions.get(public_key, 0) > 1
        )
        unlocked_progress: frozenset[tuple] = frozenset()
        direct = info[_ACTION_INFO_DIRECT]
        if not direct and action.kind in _SETUP_ACTIONS and not state_after_action.is_lost:
            after_progress = self._immediate_progress_signatures(state_after_action)
            ignored = self._ignored_inverse_progress_signature(state_after_action, action)
            if ignored is not None:
                after_progress.discard(ignored)
            unlocked_progress = frozenset(after_progress - before_progress)
        return self._score_action_heuristic(
            value_after_action,
            action,
            repeated=repeated,
            unlocked_progress=unlocked_progress,
            info=info,
        )

    def _score_action_heuristic(
        self,
        value_after_action: float,
        action: SolitaireAction,
        *,
        repeated: bool,
        unlocked_progress: frozenset[tuple],
        info: _ActionScoreInfo,
    ) -> float:
        direct = info[_ACTION_INFO_DIRECT]
        reveals_hidden = info[_ACTION_INFO_REVEALS_HIDDEN]
        creates_empty = info[_ACTION_INFO_CREATES_EMPTY]
        return adjusted_action_score(
            value_after_action,
            action_kind=action.kind,
            moved_count=action.count,
            direct=direct,
            reveals_hidden=reveals_hidden,
            creates_empty=creates_empty,
            repeated=repeated,
            unlocked_progress=bool(unlocked_progress),
        )

    def _action_score_info(
        self,
        state: SolitaireState,
        action: SolitaireAction,
        *,
        direct: bool | None = None,
    ) -> _ActionScoreInfo:
        reveals_hidden = self._tableau_move_reveals_hidden(state, action)
        creates_empty = self._tableau_move_creates_empty_column(state, action)
        if direct is None:
            direct = (
                action.kind in _DIRECT_FOUNDATION_ACTIONS
                or action.kind == "WASTE_TO_TABLEAU"
                or reveals_hidden
            )
        return (direct, reveals_hidden, creates_empty)

    def search_leaf_rewards(self, state: SolitaireState) -> dict[int, float]:
        if state.is_won:
            return {0: 1.0}
        if self.is_terminal(state):
            return {0: 0.0}
        return {0: heuristic_to_reward(self.heuristic_fast(state, 0))}

    def policy_priors(
        self,
        state: SolitaireState,
        player_id: int,
        actions: list[SolitaireAction],
    ) -> dict[SolitaireAction, float]:
        if not actions:
            return {}
        scores = {
            action: float(solitaire_action_priority(state, action, game=self)) for action in actions
        }
        total = sum(scores.values())
        if total <= 0.0:
            p = 1.0 / len(actions)
            return {action: p for action in actions}
        return {action: score / total for action, score in scores.items()}

    def heuristic_forced_action(
        self,
        state: SolitaireState,
        player_id: int,
        actions: list[SolitaireAction],
    ) -> SolitaireAction | None:
        """Propagate only heuristic moves that cannot reduce future mobility."""
        del player_id
        if len(actions) == 1:
            return actions[0]
        safe = [action for action in actions if _is_safe_foundation_action(state, action)]
        if not safe:
            return None
        return max(
            safe,
            key=lambda action: (
                _foundation_action_reveals_hidden(state, action),
                solitaire_action_priority(state, action, game=self),
            ),
        )

    @staticmethod
    def heuristic_lookahead_key(state: SolitaireState) -> tuple:
        return state.canonical_public_position_key()

    def heuristic_lookahead_actions(
        self,
        state: SolitaireState,
        actions: list[SolitaireAction],
    ) -> list[SolitaireAction]:
        return solitaire_dominance_actions(state, actions, game=self)

    def heuristic_should_lookahead(
        self,
        state: SolitaireState,
        greedy_action: SolitaireAction,
    ) -> bool:
        """Refine unsafe foundation commitments and true immediate cycles."""
        if (
            greedy_action.kind in _DIRECT_FOUNDATION_ACTIONS
            and not _is_safe_foundation_action(state, greedy_action)
        ):
            return True
        if greedy_action.kind != "TABLEAU_TO_TABLEAU":
            return False
        source = state.tableau[greedy_action.source_col]
        target = state.tableau[greedy_action.target_col]
        # Legal moves to an empty column start with a King. Moving the entire
        # source pile merely exchanges two interchangeable tableau columns.
        return len(source) == greedy_action.count and not target

    def search_actions(
        self,
        state: SolitaireState,
        player_id: int,
        actions: list[SolitaireAction],
    ) -> list[SolitaireAction]:
        return solitaire_pruned_search_actions(state, player_id, actions, game=self)

    @staticmethod
    def move_ordering(
        game: Game,
        state: SolitaireState,
        actions: list[SolitaireAction],
    ) -> list[SolitaireAction]:
        solitaire_game = game if isinstance(game, SolitaireGame) else None
        return sorted(
            actions,
            key=lambda action: solitaire_action_priority(
                state,
                action,
                game=solitaire_game,
            ),
            reverse=True,
        )

    def action_to_int(self, state: SolitaireState, action: SolitaireAction) -> int:
        if action.kind == "DRAW_STOCK":
            return _DRAW_SLOT
        if action.kind == "RESET_STOCK":
            return _RESET_STOCK_SLOT
        if action.kind == "WASTE_TO_FOUNDATION":
            card = state.top_waste()
            suit_idx = SUITS.index(card.suit) if card is not None else 0
            return _WASTE_TO_FOUNDATION_BASE + suit_idx
        if action.kind == "TABLEAU_TO_FOUNDATION":
            return _TABLEAU_TO_FOUNDATION_BASE + action.source_col
        if action.kind == "WASTE_TO_TABLEAU":
            return _WASTE_TO_TABLEAU_BASE + action.target_col
        if action.kind == "FOUNDATION_TO_TABLEAU":
            return (
                _FOUNDATION_TO_TABLEAU_BASE
                + action.source_col * NUM_TABLEAU_COLUMNS
                + action.target_col
            )
        if action.kind == "TABLEAU_TO_TABLEAU":
            return (
                _TABLEAU_TO_TABLEAU_BASE
                + ((action.source_col * NUM_TABLEAU_COLUMNS + action.target_col) * _MAX_MOVE_COUNT)
                + (action.count - 1)
            )
        raise ValueError(f"Cannot encode solitaire action: {action!r}")

    def int_to_action(
        self,
        state: SolitaireState,
        action_int: int,
    ) -> SolitaireAction | None:
        if not 0 <= action_int < self.num_distinct_actions:
            return None
        for action in self.legal_actions(state):
            if self.action_to_int(state, action) == action_int:
                return action
        return None

    def observation(self, state: SolitaireState, player_id: int) -> dict[str, Any]:
        return {
            "current_player": 0,
            "turn": state.turn,
            "stock_size": len(state.stock),
            "stock_order_known": state.stock_order_known,
            "stock": (
                [card.to_payload() for card in state.stock] if state.stock_order_known else None
            ),
            "lost_reason": state.lost_reason,
            "waste": [card.to_payload() for card in state.waste],
            "foundations": {
                suit: [card.to_payload() for card in state.foundations[suit]] for suit in SUITS
            },
            "tableau": [
                [
                    {
                        "face_up": entry.face_up,
                        "card": entry.card.to_payload() if entry.face_up else None,
                    }
                    for entry in col
                ]
                for col in state.tableau
            ],
        }

    def observation_string(self, state: SolitaireState, player_id: int) -> str:
        return self.render_state(state, reveal_hidden=False)

    def observation_tensor(
        self,
        state: SolitaireState,
        player_id: int,
    ) -> list[float]:
        t: list[float] = []
        t.append(len(state.stock) / 24.0)
        t.append(1.0 if state.stock_order_known else 0.0)
        t.append(len(state.waste) / 24.0)
        t.append(state.foundation_count / DECK_SIZE)
        t.append(state.face_up_tableau_count / 28.0)
        t.append(state.face_down_tableau_count / INITIAL_TABLEAU_HIDDEN_CARDS)
        t.append(min(1.0, state.turn / max(1, self.max_game_length)))
        public_repeats = state.seen_public_positions.get(
            state.public_position_key(),
            0,
        )
        t.append(min(1.0, public_repeats / 10.0))
        t.append(1.0 if state.is_lost else 0.0)
        for slot in range(24):
            card_id = state.waste[slot].id if slot < len(state.waste) else None
            _append_card_one_hot(t, card_id)
        for slot in range(24):
            card_id = (
                state.stock[slot].id
                if state.stock_order_known and slot < len(state.stock)
                else None
            )
            _append_card_one_hot(t, card_id)
        for suit in SUITS:
            t.append(len(state.foundations[suit]) / 13.0)
        for col in state.tableau:
            for row in range(DECK_SIZE):
                entry = col[row] if row < len(col) else None
                if entry is None:
                    t.extend((1.0, 0.0, 0.0))
                    _append_card_one_hot(t, None)
                elif not entry.face_up:
                    t.extend((0.0, 1.0, 0.0))
                    _append_card_one_hot(t, None)
                else:
                    t.extend((0.0, 0.0, 1.0))
                    _append_card_one_hot(t, entry.card.id)
        return t

    def information_state_key(
        self,
        state: SolitaireState,
        player_id: int,
    ) -> Any:
        return (
            tuple(card.id for card in state.stock) if state.stock_order_known else len(state.stock),
            state.stock_order_known,
            tuple(card.id for card in state.waste),
            tuple((suit, tuple(card.id for card in state.foundations[suit])) for suit in SUITS),
            tuple(
                tuple((entry.card.id if entry.face_up else None, entry.face_up) for entry in col)
                for col in state.tableau
            ),
            state.turn,
        )

    def state_key(self, state: SolitaireState) -> Any:
        """Exact key for local search caches.

        Solitaire evaluation and terminal behavior depend on repeated-position
        history, so the key includes both private and public repeat counters.
        This is intentionally exact rather than compact.
        """

        return state.exact_state_key()

    def sample_determinization(
        self,
        state: SolitaireState,
        player_id: int,
        rng: _random.Random | None = None,
    ) -> SolitaireState:
        rng = rng or _random.Random()
        world = state.copy()
        known_ids = set()
        for card in world.waste:
            known_ids.add(card.id)
        for pile in world.foundations.values():
            for card in pile:
                known_ids.add(card.id)
        for col in world.tableau:
            for entry in col:
                if entry.face_up:
                    known_ids.add(entry.card.id)
        if world.stock_order_known:
            for card in world.stock:
                known_ids.add(card.id)

        hidden_slots: list[tuple[str, int]] = []
        for col_idx, col in enumerate(world.tableau):
            for row_idx, entry in enumerate(col):
                if not entry.face_up:
                    hidden_slots.append(("tableau", col_idx * 100 + row_idx))
        stock_size = 0 if world.stock_order_known else len(world.stock)

        hidden_cards = [card for card in full_deck() if card.id not in known_ids]
        if len(hidden_cards) != len(hidden_slots) + stock_size:
            raise RuntimeError("Solitaire determinization hidden-card invariant failed")
        rng.shuffle(hidden_cards)

        cursor = 0
        for _, packed_idx in hidden_slots:
            col_idx = packed_idx // 100
            row_idx = packed_idx % 100
            world.tableau[col_idx][row_idx] = TableauCard(hidden_cards[cursor], False)
            cursor += 1
        if not world.stock_order_known:
            world.stock = hidden_cards[cursor:]
        current_public_count = max(
            1,
            state.seen_public_positions.get(state.public_position_key(), 1),
        )
        world.seen_positions = {world.position_key(): current_public_count}
        world.seen_public_positions = dict(state.seen_public_positions)
        return world

    def redact(self, state: SolitaireState, player_id: int) -> SolitaireState:
        redacted = state.copy()
        placeholder = Card("clubs", 1)
        for col in redacted.tableau:
            for row_idx, entry in enumerate(col):
                if not entry.face_up:
                    col[row_idx] = TableauCard(placeholder, False)
        if not redacted.stock_order_known:
            redacted.stock = [placeholder for _ in redacted.stock]
        redacted.seen_positions = {}
        redacted.seen_public_positions = {}
        return redacted

    def render_state(self, state: SolitaireState, reveal_hidden: bool = True) -> str:
        top_waste = state.top_waste()
        lines = [
            f"Turn {state.turn} | Stock {len(state.stock)} | "
            f"Waste {top_waste.label if top_waste else '--'} | "
            f"Foundations {state.foundation_count}/{DECK_SIZE}"
        ]
        for suit in SUITS:
            top = state.foundations[suit][-1] if state.foundations[suit] else None
            lines.append(f"  {suit}: {top.label if top else '--'}")
        lines.append("")
        max_len = max((len(col) for col in state.tableau), default=0)
        for row in range(max_len):
            cells = []
            for col in state.tableau:
                if row >= len(col):
                    cells.append("   ")
                else:
                    entry = col[row]
                    if entry.face_up or reveal_hidden:
                        cells.append(f"{entry.card.label:>3}")
                    else:
                        cells.append(" ##")
            lines.append(" ".join(cells))
        if state.is_won:
            lines.append("Won")
        elif self.is_terminal(state):
            lines.append("Blocked")
        return "\n".join(lines)

    def render_action(self, action: SolitaireAction) -> str:
        if action.kind == "DRAW_STOCK":
            return "Draw 3 from stock"
        if action.kind == "RESET_STOCK":
            return "Recycle waste into stock"
        if action.kind == "WASTE_TO_FOUNDATION":
            return "Waste to foundation"
        if action.kind == "TABLEAU_TO_FOUNDATION":
            return f"Column {action.source_col + 1} to foundation"
        if action.kind == "WASTE_TO_TABLEAU":
            return f"Waste to column {action.target_col + 1}"
        if action.kind == "FOUNDATION_TO_TABLEAU":
            return f"{SUITS[action.source_col]} foundation to column {action.target_col + 1}"
        if action.kind == "TABLEAU_TO_TABLEAU":
            return (
                f"Column {action.source_col + 1} to column {action.target_col + 1} ({action.count})"
            )
        return repr(action)

    def parse_action(
        self,
        state: SolitaireState,
        text: str,
    ) -> SolitaireAction | None:
        normalized = text.strip().upper().replace("-", "_")
        if normalized in {"DRAW", "DRAW_STOCK"}:
            action = SolitaireAction("DRAW_STOCK")
            return action if action in self.legal_actions(state) else None
        if normalized in {"RESET", "RESET_STOCK", "RECYCLE"}:
            action = SolitaireAction("RESET_STOCK")
            return action if action in self.legal_actions(state) else None
        return None

    def serialize_state(self, state: SolitaireState) -> str:
        return self.render_state(state, reveal_hidden=False)

    def _legal_actions_no_terminal_check(
        self,
        state: SolitaireState,
    ) -> list[SolitaireAction]:
        actions: list[SolitaireAction] = []
        tableau_targets, empty_targets, target_index = self._tableau_target_context(state)
        sequence_starts = [self._valid_tableau_sequence_starts(col) for col in state.tableau]
        if state.stock:
            actions.append(SolitaireAction("DRAW_STOCK"))
        elif state.waste:
            actions.append(SolitaireAction("RESET_STOCK"))

        waste = state.top_waste()
        if waste is not None:
            if self._can_move_to_foundation(state, waste):
                actions.append(SolitaireAction("WASTE_TO_FOUNDATION"))
            for target_col in _tableau_targets_for_card(
                waste,
                empty_targets,
                target_index,
            ):
                if target_col >= 0:
                    actions.append(
                        SolitaireAction(
                            "WASTE_TO_TABLEAU",
                            target_col=target_col,
                        )
                    )

        for suit_idx, suit in enumerate(SUITS):
            if not state.foundations[suit]:
                continue
            card = state.foundations[suit][-1]
            for target_col in _tableau_targets_for_card(
                card,
                empty_targets,
                target_index,
            ):
                actions.append(
                    SolitaireAction(
                        "FOUNDATION_TO_TABLEAU",
                        source_col=suit_idx,
                        target_col=target_col,
                    )
                )

        for source_col in range(NUM_TABLEAU_COLUMNS):
            col = state.tableau[source_col]
            if not col:
                continue
            top = col[-1]
            if top.face_up and self._can_move_to_foundation(state, top.card):
                actions.append(
                    SolitaireAction(
                        "TABLEAU_TO_FOUNDATION",
                        source_col=source_col,
                    )
                )

            for start_idx in sequence_starts[source_col]:
                count = len(col) - start_idx
                moving_card = col[start_idx].card
                for target_col in _tableau_targets_for_card(
                    moving_card,
                    empty_targets,
                    target_index,
                ):
                    if target_col == source_col:
                        continue
                    actions.append(
                        SolitaireAction(
                            "TABLEAU_TO_TABLEAU",
                            source_col=source_col,
                            target_col=target_col,
                            count=count,
                        )
                    )
        return actions

    def _has_legal_actions_no_terminal_check(self, state: SolitaireState) -> bool:
        if state.stock or state.waste:
            return True

        tableau_targets, empty_targets, target_index = self._tableau_target_context(state)
        for pile in state.foundations.values():
            if pile and _tableau_targets_for_card(pile[-1], empty_targets, target_index):
                return True

        for source_col, col in enumerate(state.tableau):
            if not col:
                continue
            top = col[-1]
            if top.face_up and self._can_move_to_foundation(state, top.card):
                return True
            for start_idx in self._valid_tableau_sequence_starts(col):
                moving_card = col[start_idx].card
                for target_col in _tableau_targets_for_card(
                    moving_card,
                    empty_targets,
                    target_index,
                ):
                    if target_col != source_col:
                        return True
        return False

    def _is_legal_action(
        self,
        state: SolitaireState,
        action: SolitaireAction,
    ) -> bool:
        if state.is_won or state.is_lost or state.turn >= self.max_game_length:
            return False
        if action.kind == "DRAW_STOCK":
            return bool(state.stock)
        if action.kind == "RESET_STOCK":
            return not state.stock and bool(state.waste)
        if action.kind == "WASTE_TO_FOUNDATION":
            waste = state.top_waste()
            return waste is not None and self._can_move_to_foundation(state, waste)
        if action.kind == "WASTE_TO_TABLEAU":
            waste = state.top_waste()
            return (
                waste is not None
                and 0 <= action.target_col < NUM_TABLEAU_COLUMNS
                and self._can_place_on_tableau(state, waste, action.target_col)
            )
        if action.kind == "TABLEAU_TO_FOUNDATION":
            if not 0 <= action.source_col < NUM_TABLEAU_COLUMNS:
                return False
            source = state.tableau[action.source_col]
            if not source or not source[-1].face_up:
                return False
            return self._can_move_to_foundation(state, source[-1].card)
        if action.kind == "FOUNDATION_TO_TABLEAU":
            if not 0 <= action.source_col < len(SUITS):
                return False
            if not 0 <= action.target_col < NUM_TABLEAU_COLUMNS:
                return False
            pile = state.foundations[SUITS[action.source_col]]
            return bool(pile) and self._can_place_on_tableau(
                state,
                pile[-1],
                action.target_col,
            )
        if action.kind == "TABLEAU_TO_TABLEAU":
            if not 0 <= action.source_col < NUM_TABLEAU_COLUMNS:
                return False
            if not 0 <= action.target_col < NUM_TABLEAU_COLUMNS:
                return False
            if action.source_col == action.target_col or action.count <= 0:
                return False
            source = state.tableau[action.source_col]
            if action.count > len(source):
                return False
            start_idx = len(source) - action.count
            if start_idx not in self._valid_tableau_sequence_starts(source):
                return False
            return self._can_place_on_tableau(
                state,
                source[start_idx].card,
                action.target_col,
            )
        return False

    def _can_move_to_foundation(self, state: SolitaireState, card: Card) -> bool:
        return _card_can_move_to_foundation(state, card)

    def _can_place_on_tableau(
        self,
        state: SolitaireState,
        card: Card,
        target_col: int,
    ) -> bool:
        target = state.tableau[target_col]
        if not target:
            return True
        top = target[-1]
        if not top.face_up:
            return False
        return self._can_place_on_tableau_target(card, top.card)

    @staticmethod
    def _tableau_targets(state: SolitaireState) -> list[Card | object | None]:
        targets: list[Card | object | None] = []
        for col in state.tableau:
            if not col:
                targets.append(None)
                continue
            top = col[-1]
            targets.append(top.card if top.face_up else _BLOCKED_TABLEAU_TARGET)
        return targets

    @staticmethod
    def _tableau_target_context(
        state: SolitaireState,
    ) -> tuple[list[Card | object | None], list[int], dict[tuple[int, str], list[int]]]:
        targets = SolitaireGame._tableau_targets(state)
        empty_targets: list[int] = []
        target_index: dict[tuple[int, str], list[int]] = {}
        for target_col, target in enumerate(targets):
            if target is None:
                empty_targets.append(target_col)
            elif target is not _BLOCKED_TABLEAU_TARGET:
                assert isinstance(target, Card)
                required_rank = target.rank - 1
                if required_rank >= 1:
                    key = (required_rank, _opposite_color(target.color))
                    target_index.setdefault(key, []).append(target_col)
        return targets, empty_targets, target_index

    @staticmethod
    def _can_place_on_tableau_target(
        card: Card,
        target: Card | object | None,
    ) -> bool:
        if target is None:
            return True
        if target is _BLOCKED_TABLEAU_TARGET:
            return False
        return target.rank == card.rank + 1 and target.color != card.color

    def _agent_action_effects(
        self,
        state: SolitaireState,
        action: SolitaireAction,
        before_progress: set[tuple],
        direct: bool,
    ) -> tuple[bool, frozenset[tuple]]:
        undo = self._apply_action_without_recording(state, action)
        try:
            key, public_key = state.position_keys()
            count = state.seen_positions.get(key, 0)
            public_count = state.seen_public_positions.get(public_key, 0)
            repeated = count > 0 or public_count > 0
            unlocked_progress: frozenset[tuple] = frozenset()
            if not direct and action.kind in _SETUP_ACTIONS and not state.is_lost:
                after_progress = self._immediate_progress_signatures(state)
                ignored = self._ignored_inverse_progress_signature(state, action)
                if ignored is not None:
                    after_progress.discard(ignored)
                unlocked_progress = frozenset(after_progress - before_progress)
            return repeated, unlocked_progress
        finally:
            self.undo_action(state, undo)

    def _is_direct_agent_progress(
        self,
        state: SolitaireState,
        action: SolitaireAction,
    ) -> bool:
        return (
            action.kind in _DIRECT_FOUNDATION_ACTIONS
            or action.kind == "WASTE_TO_TABLEAU"
            or self._tableau_move_reveals_hidden(state, action)
        )

    def _immediate_progress_signatures(self, state: SolitaireState) -> set[tuple]:
        if state.is_won or state.is_lost:
            return set()
        if state._progress_signatures_cache is not None:
            return set(state._progress_signatures_cache)

        signatures: set[tuple] = set()
        _, empty_targets, target_index = self._tableau_target_context(state)
        waste = state.top_waste()
        if waste is not None and self._can_move_to_foundation(state, waste):
            signatures.add(("foundation", "waste", waste.id))

        for source_col, col in enumerate(state.tableau):
            if not col:
                continue
            top = col[-1]
            if top.face_up and self._can_move_to_foundation(state, top.card):
                signatures.add(("foundation", "tableau", source_col, top.card.id))

            for start_idx in self._valid_tableau_sequence_starts(col):
                if start_idx == 0 or col[start_idx - 1].face_up:
                    continue
                moving_card = col[start_idx].card
                count = len(col) - start_idx
                for target_col in _tableau_targets_for_card(
                    moving_card,
                    empty_targets,
                    target_index,
                ):
                    if target_col == source_col:
                        continue
                    signatures.add(
                        (
                            "reveal",
                            source_col,
                            target_col,
                            moving_card.id,
                            count,
                        )
                    )
        state._progress_signatures_cache = frozenset(signatures)
        return signatures

    def _ignored_inverse_progress_signature(
        self,
        state: SolitaireState,
        action: SolitaireAction,
    ) -> tuple | None:
        if action.kind != "FOUNDATION_TO_TABLEAU":
            return None
        if not state.tableau[action.target_col]:
            return None
        moved_card = state.tableau[action.target_col][-1].card
        return ("foundation", "tableau", action.target_col, moved_card.id)

    @staticmethod
    def _tableau_move_reveals_hidden(
        state: SolitaireState,
        action: SolitaireAction,
    ) -> bool:
        if action.kind != "TABLEAU_TO_TABLEAU":
            return False
        source = state.tableau[action.source_col]
        return len(source) > action.count and not source[-action.count - 1].face_up

    @staticmethod
    def _tableau_move_creates_empty_column(
        state: SolitaireState,
        action: SolitaireAction,
    ) -> bool:
        if action.kind != "TABLEAU_TO_TABLEAU":
            return False
        return len(state.tableau[action.source_col]) == action.count and bool(
            state.tableau[action.target_col]
        )

    @staticmethod
    def _is_valid_tableau_sequence(sequence: list[TableauCard]) -> bool:
        if not sequence or any(not entry.face_up for entry in sequence):
            return False
        for upper, lower in zip(sequence, sequence[1:]):
            if upper.card.rank != lower.card.rank + 1:
                return False
            if upper.card.color == lower.card.color:
                return False
        return True

    @staticmethod
    def _valid_tableau_sequence_starts(col: list[TableauCard]) -> list[int]:
        return list(_valid_tableau_sequence_starts_cached(_tableau_sequence_key(col)))

    @staticmethod
    def _flip_exposed_top(state: SolitaireState, col_idx: int) -> None:
        if not state.tableau[col_idx]:
            return
        top = state.tableau[col_idx][-1]
        if not top.face_up:
            state.tableau[col_idx][-1] = top.flipped_up()


_SEARCH_NEUTRAL_TABLEAU_CAP = 6
_SEARCH_NEUTRAL_MOVE_COUNT_CAP = 3


def solitaire_action_priority(
    state: SolitaireState,
    action: SolitaireAction,
    *,
    game: SolitaireGame | None = None,
) -> int:
    """Cheap public-information move priority used by Solitaire search hooks."""

    if action.kind in _DIRECT_FOUNDATION_ACTIONS:
        safe_bonus = 2000 if _is_safe_foundation_action(state, action) else 0
        reveal_bonus = 500 if _foundation_action_reveals_hidden(state, action) else 0
        return 6000 + safe_bonus + reveal_bonus + _foundation_action_rank(state, action)
    if action.kind == "TABLEAU_TO_TABLEAU":
        if SolitaireGame._tableau_move_reveals_hidden(state, action):
            return 6000 + min(action.count, _MAX_MOVE_COUNT)
        if _tableau_move_exposes_foundation_candidate(state, action):
            return 5000 + min(action.count, _MAX_MOVE_COUNT)
        if SolitaireGame._tableau_move_creates_empty_column(state, action):
            return 3000 + min(action.count, _MAX_MOVE_COUNT)
        return 1000 + min(action.count, _MAX_MOVE_COUNT)
    if action.kind == "WASTE_TO_TABLEAU":
        if game is None or _waste_to_tableau_is_useful(
            game,
            state,
            action,
            game._immediate_progress_signatures(state),
        ):
            return 4500
        return 900
    if action.kind == "DRAW_STOCK":
        return 3500
    if action.kind == "RESET_STOCK":
        return 600
    if action.kind == "FOUNDATION_TO_TABLEAU":
        if game is not None and _foundation_to_tableau_is_gated(
            game,
            state,
            action,
            game._immediate_progress_signatures(state),
        ):
            return 500
        return 10
    return 1


def solitaire_dominance_actions(
    state: SolitaireState,
    actions: list[SolitaireAction],
    *,
    game: SolitaireGame,
) -> list[SolitaireAction]:
    """Search-only exact/conservative dominance reduction.

    Root heuristic scoring still receives every legal move. This helper is
    used only below the root of bounded look-ahead.
    """
    if not actions:
        return []
    selected = solitaire_pruned_search_actions(state, 0, actions, game=game)
    useful: list[SolitaireAction] = []
    empty_king_classes: set[tuple[int, int, int]] = set()
    for action in selected:
        if action.kind in _STOCK_FLOW_ACTIONS and _action_would_repeat(game, state, action):
            continue
        if action.kind == "TABLEAU_TO_TABLEAU":
            source = state.tableau[action.source_col]
            target = state.tableau[action.target_col]
            if len(source) == action.count and not target:
                # Moving a complete King stack between empty columns only
                # permutes interchangeable columns.
                continue
            if not target and source:
                moving = source[-action.count].card
                key = (action.source_col, action.count, moving.id)
                if key in empty_king_classes:
                    continue
                empty_king_classes.add(key)
        useful.append(action)
    return sorted(
        _dedupe_actions(useful),
        key=lambda action: solitaire_action_priority(state, action, game=game),
        reverse=True,
    )


def solitaire_pruned_search_actions(
    state: SolitaireState,
    player_id: int,
    actions: list[SolitaireAction],
    *,
    game: SolitaireGame,
    neutral_cap: int = _SEARCH_NEUTRAL_TABLEAU_CAP,
) -> list[SolitaireAction]:
    """Return a conservative legal subset for explicit pruned search profiles."""

    if neutral_cap < 1:
        raise ValueError("neutral_cap must be >= 1")
    if not actions:
        return []

    before_progress = game._immediate_progress_signatures(state)
    direct_foundation: list[SolitaireAction] = []
    reveal_tableau: list[SolitaireAction] = []
    expose_foundation: list[SolitaireAction] = []
    useful_waste: list[SolitaireAction] = []
    stock_flow: list[SolitaireAction] = []
    empty_setup: list[SolitaireAction] = []
    gated_foundation_backtrack: list[SolitaireAction] = []
    neutral_by_pair: dict[tuple[int, int], SolitaireAction] = {}

    for action in actions:
        if action.kind in _DIRECT_FOUNDATION_ACTIONS:
            direct_foundation.append(action)
            continue
        if action.kind in _STOCK_FLOW_ACTIONS:
            stock_flow.append(action)
            continue
        if action.kind == "WASTE_TO_TABLEAU":
            if _waste_to_tableau_is_useful(game, state, action, before_progress):
                useful_waste.append(action)
            continue
        if action.kind == "FOUNDATION_TO_TABLEAU":
            if _foundation_to_tableau_is_gated(game, state, action, before_progress):
                gated_foundation_backtrack.append(action)
            continue
        if action.kind != "TABLEAU_TO_TABLEAU":
            continue
        if SolitaireGame._tableau_move_reveals_hidden(state, action):
            reveal_tableau.append(action)
            continue
        if _tableau_move_exposes_foundation_candidate(state, action):
            expose_foundation.append(action)
            continue
        if SolitaireGame._tableau_move_creates_empty_column(state, action):
            empty_setup.append(action)
            continue
        pair = (action.source_col, action.target_col)
        current = neutral_by_pair.get(pair)
        if current is None or action.count < current.count:
            neutral_by_pair[pair] = action

    fresh_stock_flow = [
        action for action in stock_flow if not _action_would_repeat(game, state, action)
    ]

    for progress_stage in (
        direct_foundation,
        reveal_tableau,
        expose_foundation,
        useful_waste,
        fresh_stock_flow,
    ):
        if progress_stage:
            return _dedupe_actions(progress_stage)

    selected: list[SolitaireAction] = []
    selected.extend(empty_setup)
    selected.extend(gated_foundation_backtrack)

    neutral = sorted(
        neutral_by_pair.values(),
        key=lambda action: (action.count, action.source_col, action.target_col),
    )
    short_neutral = [action for action in neutral if action.count <= _SEARCH_NEUTRAL_MOVE_COUNT_CAP]
    if short_neutral:
        neutral = short_neutral
    selected.extend(neutral[:neutral_cap])
    if not selected and stock_flow:
        selected.extend(stock_flow)

    if not any(action.kind not in _STOCK_FLOW_ACTIONS for action in selected):
        fallback_non_stock = [
            action
            for action in sorted(
                actions,
                key=lambda candidate: solitaire_action_priority(
                    state,
                    candidate,
                    game=game,
                ),
                reverse=True,
            )
            if action.kind not in _STOCK_FLOW_ACTIONS
        ]
        selected.extend(fallback_non_stock[:neutral_cap])

    if not selected:
        return sorted(
            actions,
            key=lambda action: solitaire_action_priority(state, action, game=game),
            reverse=True,
        )[:neutral_cap]
    return _dedupe_actions(selected)


def _foundation_action_rank(state: SolitaireState, action: SolitaireAction) -> int:
    if action.kind == "WASTE_TO_FOUNDATION":
        card = state.top_waste()
    elif action.kind == "TABLEAU_TO_FOUNDATION":
        card = state.top_tableau_card(action.source_col)
    else:
        card = None
    return card.rank if card is not None else 0


def _foundation_action_card(
    state: SolitaireState,
    action: SolitaireAction,
) -> Card | None:
    if action.kind == "WASTE_TO_FOUNDATION":
        return state.top_waste()
    if action.kind == "TABLEAU_TO_FOUNDATION":
        return state.top_tableau_card(action.source_col)
    return None


def _foundation_action_reveals_hidden(
    state: SolitaireState,
    action: SolitaireAction,
) -> bool:
    if action.kind != "TABLEAU_TO_FOUNDATION":
        return False
    source = state.tableau[action.source_col]
    return len(source) >= 2 and not source[-2].face_up


def _is_safe_foundation_action(
    state: SolitaireState,
    action: SolitaireAction,
) -> bool:
    """Whether moving this card up cannot remove a needed tableau parent."""
    card = _foundation_action_card(state, action)
    if card is None or not _card_can_move_to_foundation(state, card):
        return False
    if card.rank <= 2:
        return True
    opposite_suits = (
        ("clubs", "spades") if card.color == "red" else ("diamonds", "hearts")
    )
    return all(len(state.foundations[suit]) >= card.rank - 1 for suit in opposite_suits)


def _waste_to_tableau_is_useful(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
    before_progress: set[tuple],
) -> bool:
    if action.kind != "WASTE_TO_TABLEAU" or not state.waste:
        return False
    if not state.tableau[action.target_col]:
        return True
    return bool(_unlocked_progress_after(game, state, action, before_progress))


def _foundation_to_tableau_is_gated(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
    before_progress: set[tuple],
) -> bool:
    if action.kind != "FOUNDATION_TO_TABLEAU":
        return False
    if _unlocked_progress_after(game, state, action, before_progress):
        return True
    return _current_position_is_repeated(state) and not _action_would_repeat(
        game,
        state,
        action,
    )


def _unlocked_progress_after(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
    before_progress: set[tuple],
) -> frozenset[tuple]:
    undo = game._apply_action_without_recording(state, action)
    try:
        if state.is_lost:
            return frozenset()
        after_progress = game._immediate_progress_signatures(state)
        ignored = _ignored_progress_signature_after_action(game, state, action)
        if ignored is not None:
            after_progress.discard(ignored)
        return frozenset(after_progress - before_progress)
    finally:
        game.undo_action(state, undo)


def _ignored_progress_signature_after_action(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
) -> tuple | None:
    ignored = game._ignored_inverse_progress_signature(state, action)
    if ignored is not None:
        return ignored
    if action.kind != "WASTE_TO_TABLEAU" or not state.tableau[action.target_col]:
        return None
    moved_card = state.tableau[action.target_col][-1].card
    return ("foundation", "tableau", action.target_col, moved_card.id)


def _current_position_is_repeated(state: SolitaireState) -> bool:
    key, public_key = state.position_keys()
    return (
        state.seen_positions.get(key, 0) > 1 or state.seen_public_positions.get(public_key, 0) > 1
    )


def _action_would_repeat(
    game: SolitaireGame,
    state: SolitaireState,
    action: SolitaireAction,
) -> bool:
    undo = game._apply_action_without_recording(state, action)
    try:
        key, public_key = state.position_keys()
        return (
            state.seen_positions.get(key, 0) > 0
            or state.seen_public_positions.get(public_key, 0) > 0
        )
    finally:
        game.undo_action(state, undo)


def _dedupe_actions(actions: list[SolitaireAction]) -> list[SolitaireAction]:
    deduped: list[SolitaireAction] = []
    for action in actions:
        if action not in deduped:
            deduped.append(action)
    return deduped


def solitaire_rollout_priority_actions(state: SolitaireState) -> list[SolitaireAction]:
    """Return the highest-priority legal actions without building every move.

    This is the rollout analogue of Kingdomino's "best placement" shortcut:
    MCTS rollouts only need one high-priority legal move, while full root/tree
    search still receives the complete legal action set through
    ``legal_actions``.
    """

    best_score = -1
    candidates: list[SolitaireAction] = []
    scoring_game: SolitaireGame | None = None

    def score_action(action: SolitaireAction) -> int:
        nonlocal scoring_game
        if action.kind in {"WASTE_TO_TABLEAU", "FOUNDATION_TO_TABLEAU"}:
            if scoring_game is None:
                scoring_game = SolitaireGame()
            return solitaire_action_priority(state, action, game=scoring_game)
        return solitaire_action_priority(state, action)

    def add(action: SolitaireAction) -> None:
        nonlocal best_score, candidates
        score = score_action(action)
        if score > best_score:
            best_score = score
            candidates = [action]
        elif score == best_score:
            candidates.append(action)

    waste = state.top_waste()
    if waste is not None and _card_can_move_to_foundation(state, waste):
        add(SolitaireAction("WASTE_TO_FOUNDATION"))

    for source_col, col in enumerate(state.tableau):
        if not col:
            continue
        top = col[-1]
        if top.face_up and _card_can_move_to_foundation(state, top.card):
            add(SolitaireAction("TABLEAU_TO_FOUNDATION", source_col=source_col))

    tableau_targets, empty_targets, target_index = SolitaireGame._tableau_target_context(state)
    sequence_starts = [SolitaireGame._valid_tableau_sequence_starts(col) for col in state.tableau]

    for source_col, col in enumerate(state.tableau):
        for start_idx in sequence_starts[source_col]:
            if start_idx == 0 or col[start_idx - 1].face_up:
                continue
            count = len(col) - start_idx
            moving_card = col[start_idx].card
            for target_col in _tableau_targets_for_card(
                moving_card,
                empty_targets,
                target_index,
            ):
                if target_col == source_col:
                    continue
                add(
                    SolitaireAction(
                        "TABLEAU_TO_TABLEAU",
                        source_col=source_col,
                        target_col=target_col,
                        count=count,
                    )
                )
    if best_score >= 6001:
        return candidates

    if waste is not None:
        for target_col in _tableau_targets_for_card(
            waste,
            empty_targets,
            target_index,
        ):
            add(SolitaireAction("WASTE_TO_TABLEAU", target_col=target_col))

    for source_col, col in enumerate(state.tableau):
        for start_idx in sequence_starts[source_col]:
            count = len(col) - start_idx
            action_base = {
                "source_col": source_col,
                "count": count,
            }
            moving_card = col[start_idx].card
            for target_col in _tableau_targets_for_card(
                moving_card,
                empty_targets,
                target_index,
            ):
                if target_col == source_col:
                    continue
                action = SolitaireAction(
                    "TABLEAU_TO_TABLEAU",
                    target_col=target_col,
                    **action_base,
                )
                if _tableau_move_exposes_foundation_candidate(state, action):
                    add(action)
    if best_score >= 5001:
        return candidates

    for source_col, col in enumerate(state.tableau):
        for start_idx in sequence_starts[source_col]:
            count = len(col) - start_idx
            moving_card = col[start_idx].card
            for target_col in _tableau_targets_for_card(
                moving_card,
                empty_targets,
                target_index,
            ):
                if target_col == source_col:
                    continue
                action = SolitaireAction(
                    "TABLEAU_TO_TABLEAU",
                    source_col=source_col,
                    target_col=target_col,
                    count=count,
                )
                if SolitaireGame._tableau_move_creates_empty_column(state, action):
                    add(action)

    if state.stock:
        add(SolitaireAction("DRAW_STOCK"))
    elif state.waste:
        add(SolitaireAction("RESET_STOCK"))
    if candidates:
        return candidates

    for source_col, col in enumerate(state.tableau):
        for start_idx in sequence_starts[source_col]:
            count = len(col) - start_idx
            moving_card = col[start_idx].card
            for target_col in _tableau_targets_for_card(
                moving_card,
                empty_targets,
                target_index,
            ):
                if target_col == source_col:
                    continue
                add(
                    SolitaireAction(
                        "TABLEAU_TO_TABLEAU",
                        source_col=source_col,
                        target_col=target_col,
                        count=count,
                    )
                )
    if candidates:
        return candidates

    for suit_idx, suit in enumerate(SUITS):
        if not state.foundations[suit]:
            continue
        card = state.foundations[suit][-1]
        for target_col in _tableau_targets_for_card(
            card,
            empty_targets,
            target_index,
        ):
            add(
                SolitaireAction(
                    "FOUNDATION_TO_TABLEAU",
                    source_col=suit_idx,
                    target_col=target_col,
                )
            )
    return candidates


def _tableau_targets_for_card(
    card: Card,
    empty_targets: list[int],
    target_index: dict[tuple[int, str], list[int]],
) -> list[int]:
    indexed = target_index.get((card.rank, card.color), [])
    if not empty_targets:
        return list(indexed)
    if not indexed:
        return list(empty_targets)
    return [*empty_targets, *indexed]


def _card_can_move_to_foundation(state: SolitaireState, card: Card) -> bool:
    return card.rank == len(state.foundations[card.suit]) + 1


def _opposite_color(color: str) -> str:
    return "red" if color == "black" else "black"


def _tableau_sequence_key(col: list[TableauCard]) -> tuple[tuple[int, str, bool], ...]:
    return tuple((entry.card.rank, entry.card.color, entry.face_up) for entry in col)


@lru_cache(maxsize=8192)
def _valid_tableau_sequence_starts_cached(
    col_key: tuple[tuple[int, str, bool], ...],
) -> tuple[int, ...]:
    starts: list[int] = []
    for idx in range(len(col_key) - 1, -1, -1):
        rank, color, face_up = col_key[idx]
        if not face_up:
            break
        if idx < len(col_key) - 1:
            lower_rank, lower_color, _ = col_key[idx + 1]
            if rank != lower_rank + 1:
                break
            if color == lower_color:
                break
        starts.append(idx)
    starts.reverse()
    return tuple(starts)


def _tableau_move_exposes_foundation_candidate(
    state: SolitaireState,
    action: SolitaireAction,
) -> bool:
    if action.kind != "TABLEAU_TO_TABLEAU":
        return False
    source = state.tableau[action.source_col]
    remaining = len(source) - action.count
    if remaining <= 0:
        return False
    exposed = source[remaining - 1]
    return exposed.face_up and _card_can_move_to_foundation(state, exposed.card)


def _append_card_one_hot(values: list[float], card_id: int | None) -> None:
    for candidate_id in range(DECK_SIZE):
        values.append(1.0 if card_id == candidate_id else 0.0)
