"""Klondike solitaire game interface."""

from __future__ import annotations

import random as _random
from collections.abc import Callable
from typing import Any

from algorithms.constants import ALPHABETA_DEPTH_BY_GAME, heuristic_to_reward
from engine.game import Game, GameType
from games.solitaire import encoding, information, observations, placement, rollout, rules, tactics
from games.solitaire.cards import DECK_SIZE, SUITS
from games.solitaire.evaluation import (
    evaluate,
    evaluate_fast,
    evaluate_non_terminal,
)
from games.solitaire.state import (
    DRAW_COUNT,
    SolitaireAction,
    SolitaireState,
    TableauCard,
    UndoToken,
)
from games.solitaire.strategy import (
    _tableau_move_creates_empty_column,
    _tableau_move_reveals_hidden,
    priority_key,
)
from games.solitaire.strategy import (
    solitaire_action_priority as solitaire_action_priority,
)
from games.solitaire.strategy import (
    solitaire_dominance_actions as solitaire_dominance_actions,
)
from games.solitaire.strategy import (
    solitaire_pruned_search_actions as solitaire_pruned_search_actions,
)


class SolitaireGame(Game[SolitaireState, SolitaireAction]):
    """Single-player Klondike solitaire.

    The tableau builds downward with alternating colors. Foundations build by
    suit from Ace to King, matching the rule that aces start the four families.
    Initial deal is seeded and reproducible.
    """

    HEURISTIC_RANGE = (-1.0, 1.0)

    def __init__(self, seed: int | None = None, rules_variant: str = "classic_klondike") -> None:
        if rules_variant not in {"classic_klondike", "legacy_any_rank"}:
            raise ValueError(f"Unknown Solitaire rules variant: {rules_variant!r}")
        self._seed = seed
        self.rules_variant = rules_variant

    @property
    def rules_version(self) -> int:
        return 2 if self.rules_variant == "classic_klondike" else 1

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
        return ALPHABETA_DEPTH_BY_GAME["solitaire"]

    def recommended_mcts_truncation(self) -> int:
        return 25

    @property
    def num_distinct_actions(self) -> int:
        return encoding._NUM_ACTIONS

    def initial_state(self) -> SolitaireState:
        return SolitaireState.new_game(seed=self._seed, rules_variant=self.rules_variant)

    def clone_state(self, state: SolitaireState) -> SolitaireState:
        return state.copy()

    def initial_state_for_seed(self, seed: int) -> SolitaireState:
        return SolitaireState.new_game(seed=seed, rules_variant=self.rules_variant)

    def current_player(self, state: SolitaireState) -> int:
        return 0

    def legal_actions(self, state: SolitaireState) -> list[SolitaireAction]:
        self._require_variant(state)
        if state.is_won or state.is_lost or state.turn >= self.max_game_length:
            return []
        return self._legal_actions_no_terminal_check(state)

    def _require_variant(self, state: SolitaireState) -> None:
        if state.rules_variant != self.rules_variant:
            raise ValueError("Solitaire state and game rules variants differ")

    def legal_actions_rollout(self, state: SolitaireState) -> list[SolitaireAction]:
        return self.legal_actions(state)

    def default_rollout_policy(
        self,
    ) -> Callable[[Game, SolitaireState, _random.Random], SolitaireAction | None]:
        return rollout.heuristic_rollout_policy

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
            "rules_variant": self.rules_variant,
            "rules_version": self.rules_version,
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
            return float(evaluator(self, state, player_id))
        return evaluate_non_terminal(self, state, player_id)

    def search_leaf_rewards(self, state: SolitaireState) -> dict[int, float]:
        if state.is_won:
            return {0: 1.0}
        if self.is_terminal(state):
            return {0: 0.0}
        return {0: heuristic_to_reward(self.heuristic_fast(state, 0))}

    @staticmethod
    def heuristic_lookahead_key(state: SolitaireState) -> tuple:
        return state.canonical_public_position_key()

    # Bind implementation functions without extra calls on search paths.
    heuristic_action_score = tactics.heuristic_action_score
    _candidate_repeat_counts = tactics._candidate_repeat_counts
    _candidate_value_after_unrecorded_action = tactics._candidate_value_after_unrecorded_action
    action_heuristic = tactics.action_heuristic
    action_heuristic_context = tactics.action_heuristic_context
    action_heuristic_from_context = tactics.action_heuristic_from_context
    _score_action_heuristic = tactics._score_action_heuristic
    _action_score_info = tactics._action_score_info
    policy_priors = tactics.policy_priors
    heuristic_forced_action = tactics.heuristic_forced_action
    heuristic_lookahead_actions = tactics.heuristic_lookahead_actions
    heuristic_should_lookahead = tactics.heuristic_should_lookahead
    search_actions = tactics.search_actions
    _agent_action_effects = tactics._agent_action_effects
    _is_direct_agent_progress = tactics._is_direct_agent_progress
    _immediate_progress_signatures = tactics._immediate_progress_signatures
    _ignored_inverse_progress_signature = tactics._ignored_inverse_progress_signature

    @staticmethod
    def move_ordering(
        game: Game,
        state: SolitaireState,
        actions: list[SolitaireAction],
    ) -> list[SolitaireAction]:
        solitaire_game = game if isinstance(game, SolitaireGame) else None
        return sorted(
            actions,
            key=priority_key(state, solitaire_game),
            reverse=True,
        )

    action_to_int = encoding.action_to_int
    int_to_action = encoding.int_to_action
    observation = observations.observation
    observation_tensor = observations.observation_tensor

    def observation_string(self, state: SolitaireState, player_id: int) -> str:
        return self.render_state(state, reveal_hidden=False)

    information_state_key = information.information_state_key
    determinization_is_unique = information.determinization_is_unique
    sample_determinization = information.sample_determinization
    redact = information.redact

    def state_key(self, state: SolitaireState) -> Any:
        """Exact key for local search caches.

        Solitaire evaluation and terminal behavior depend on repeated-position
        history, so the key includes both private and public repeat counters.
        This is intentionally exact rather than compact.
        """

        return self.rules_variant, state.exact_state_key()

    def render_state(self, state: SolitaireState, reveal_hidden: bool = True) -> str:
        top_waste = state.top_waste()
        lines = [
            f"Rules: {self.rules_variant}",
            f"Turn {state.turn} | Stock {len(state.stock)} | "
            f"Waste {top_waste.label if top_waste else '--'} | "
            f"Foundations {state.foundation_count}/{DECK_SIZE}",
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

    _legal_actions_no_terminal_check = rules._legal_actions_no_terminal_check
    _has_legal_actions_no_terminal_check = rules._has_legal_actions_no_terminal_check
    _is_legal_action = rules._is_legal_action
    _can_move_to_foundation = rules._can_move_to_foundation
    _can_place_on_tableau = rules._can_place_on_tableau
    _tableau_move_reveals_hidden = staticmethod(_tableau_move_reveals_hidden)
    _tableau_move_creates_empty_column = staticmethod(_tableau_move_creates_empty_column)

    _tableau_targets = staticmethod(placement._tableau_targets)
    _tableau_target_context = staticmethod(placement._tableau_target_context)
    _can_place_on_tableau_target = staticmethod(placement._can_place_on_tableau_target)
    _valid_tableau_sequence_starts = staticmethod(placement._valid_tableau_sequence_starts)

    @staticmethod
    def _flip_exposed_top(state: SolitaireState, col_idx: int) -> None:
        if not state.tableau[col_idx]:
            return
        top = state.tableau[col_idx][-1]
        if not top.face_up:
            state.tableau[col_idx][-1] = top.flipped_up()


def solitaire_rollout_priority_actions(state: SolitaireState) -> list[SolitaireAction]:
    """Compatibility entry point for callers without an existing game."""
    return rollout.priority_actions(state, SolitaireGame(rules_variant=state.rules_variant))
