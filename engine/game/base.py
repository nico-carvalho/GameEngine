"""
Abstract ``Game`` base class.

Aligned with Game Description Language (GDL) concepts and OpenSpiel
patterns. All board games must implement this interface to be
compatible with the framework's agents, algorithms, and experimentation
tools.

GDL Mapping:
    role(P)          → num_players / min_players / max_players
    init(F)          → initial_state()
    legal(P, M)      → legal_actions(state)  [player implicit via current_player]
    does(P, M)       → apply_action(state, action)
    next(F)          → state after apply_action
    terminal         → is_terminal(state)
    goal(P, V)       → rewards(state)
    true(F)          → embedded in state object

Extensions beyond GDL (OpenSpiel-aligned):
    game_type        → GameType flags (information, chance, sum)
    chance nodes     → is_chance_node / chance_outcomes
    observations     → observation / observation_string / observation_tensor
    action encoding  → num_distinct_actions / action_to_int / int_to_action

Modularisation note
-------------------

This file previously sat at the root of the ``engine`` package as
``engine/game.py``. The module was split (docs/archive/REFACTOR.md §8-A P2.10)
into three files (``base.py`` / ``bucket.py`` / ``types.py``) so the
ABC no longer owns utility code unrelated to its contract. The public
API is unchanged — ``from engine.game import Game`` still works via
``engine/game/__init__.py``.
"""

from __future__ import annotations

import random as _random
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Generic

from algorithms.constants import ALPHABETA_DEFAULT_DEPTH
from engine.game.types import Action, GameType, State


def _make_hashable(value: Any) -> Any:
    """Best-effort conversion of observation payloads to hashable keys."""
    if isinstance(value, dict):
        return tuple(
            (k, _make_hashable(v)) for k, v in sorted(value.items(), key=lambda item: repr(item[0]))
        )
    if isinstance(value, (list, tuple)):
        return tuple(_make_hashable(v) for v in value)
    if isinstance(value, set):
        return tuple(sorted((_make_hashable(v) for v in value), key=repr))
    if hasattr(value, "to_tuple"):
        return value.to_tuple()
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


class Game(ABC, Generic[State, Action]):
    """Abstract base class defining a board game's rules.

    Required properties are name and num_players. Implement initial_state,
    clone_state, current_player, legal_actions, apply_action, undo_action,
    is_terminal and rewards. Restore the entire position when undoing.

    Conditional contracts depend on consumers. Hide private data in player
    observations and information keys. Expose chance probabilities for
    explicit draws. Supply consistent action codes, masks and observations
    for learners that use them.

    Optional hooks include move ordering, reuse keys, rollout policies and
    fast evaluators. The default heuristic is neutral (0.0). Optimizations
    must preserve the rules and the information available to the actor.

    Type parameters:
        State:  the game state type (mutable, owned by the game)
        Action: the action type (can be tuples, dataclasses, ints, etc.)

    Class attributes:
        HEURISTIC_RANGE: Closed interval that :meth:`heuristic` and
            :meth:`heuristic_fast` must return values from. Defaults to
            ``(-1.0, 1.0)`` — every current game and every search
            algorithm (Star1 pruning, MCTS truncation reward mapping,
            heuristic-to-reward helpers) assumes this range. Games may
            *tighten* the range (e.g. ``(0.0, 1.0)`` for single-player
            puzzle games) but not widen it without updating Star1.
    """

    # Set by GameSpec.instantiate. Direct constructors remain registry-independent.
    _registry_key: str | None = None

    HEURISTIC_RANGE: tuple[float, float] = (-1.0, 1.0)

    # ------------------------------------------------------------------
    # Metadata (GDL: role)
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of the game."""
        ...

    @property
    @abstractmethod
    def num_players(self) -> int:
        """Number of players this game instance is configured for."""
        ...

    @property
    def min_players(self) -> int:
        """Minimum supported player count."""
        return self.num_players

    @property
    def max_players(self) -> int:
        """Maximum supported player count."""
        return self.num_players

    @property
    def game_type(self) -> GameType:
        """Structural properties of this game.

        Override to declare information type, chance, and reward structure.
        """
        return (
            GameType.SEQUENTIAL
            | GameType.PERFECT_INFORMATION
            | GameType.DETERMINISTIC
            | GameType.ZERO_SUM
        )

    @property
    def max_game_length(self) -> int:
        """Upper bound on the total number of actions in a game."""
        return 10_000

    @property
    def requires_chance_seed_for_reproducibility(self) -> bool:
        """Whether strict reproducibility needs an environment chance seed.

        Stochastic games with explicit chance nodes normally need both a game
        seed and an environment ``chance_seed``. Games whose randomness is
        resolved entirely when ``initial_state`` is created can override this
        to ``False`` so benchmark callers can remain strict without inventing
        unused chance seeds.
        """
        return True

    # ------------------------------------------------------------------
    # State lifecycle (GDL: init)
    # ------------------------------------------------------------------

    @abstractmethod
    def initial_state(self) -> State:
        """Create and return a fresh starting state."""
        ...

    def initial_state_for_seed(self, seed: int) -> State:
        """Recreate a seeded episode; stochastic games must preserve their options."""
        if GameType.STOCHASTIC in self.game_type:
            raise NotImplementedError("Stochastic game must implement initial_state_for_seed")
        return self.initial_state()

    @abstractmethod
    def clone_state(self, state: State) -> State:
        """Return an independent deep copy of *state*."""
        ...

    # ------------------------------------------------------------------
    # Turn information
    # ------------------------------------------------------------------

    @abstractmethod
    def current_player(self, state: State) -> int:
        """Return the id (0-indexed) of the player whose turn it is."""
        ...

    # ------------------------------------------------------------------
    # Actions (GDL: legal, does, next)
    # ------------------------------------------------------------------

    @abstractmethod
    def legal_actions(self, state: State) -> list[Action]:
        """Return all legal actions for the current player."""
        ...

    def legal_actions_rollout(self, state: State) -> list[Action]:
        """Cheaper legal-action generation for MCTS rollout.

        Defaults to ``legal_actions``. Override in games where full legality
        checks are prohibitively expensive during random playout but a
        cheaper subset of moves is sufficient for rollout quality.
        """
        return self.legal_actions(state)

    @abstractmethod
    def apply_action(self, state: State, action: Action) -> Any:
        """Apply *action* to *state* **in-place** and return an opaque undo token."""
        ...

    def apply_action_no_undo(self, state: State, action: Action) -> None:
        """Apply *action* where the caller will never undo this transition.

        MCTS operates on cloned states during selection, expansion, and rollout,
        so allocating a full undo token on every simulated move is wasted work
        for games with expensive undo snapshots. The default preserves existing
        behavior by delegating to :meth:`apply_action` and discarding the token.
        Games may override this with an equivalent no-token transition.
        """

        self.apply_action(state, action)

    @abstractmethod
    def undo_action(self, state: State, undo_token: Any) -> None:
        """Revert *state* using the undo token returned by apply_action."""
        ...

    # ------------------------------------------------------------------
    # Terminal conditions (GDL: terminal, goal)
    # ------------------------------------------------------------------

    @abstractmethod
    def is_terminal(self, state: State) -> bool:
        """Return True if the game is over."""
        ...

    @abstractmethod
    def rewards(self, state: State) -> dict[int, float]:
        """Return a mapping of player_id -> reward for a terminal state.

        Convention:
        - 1.0 for a win, 0.0 for a loss, 0.5 for a draw.
        - For score-based games, return normalized scores in [0, 1].
        """
        ...

    def terminal_utility(self, state: State, player_id: int) -> float:
        """Return terminal value in the heuristic ``[-1, 1]`` domain.

        Public match rewards remain in ``[0, 1]``. Search must not compare
        those rewards directly with heuristic leaves: a terminal loss
        (reward ``0``) would otherwise outrank a bad non-terminal position.
        """
        reward = self.rewards(state).get(player_id, 0.0)
        return 2.0 * reward - 1.0

    def terminal_utilities(self, state: State) -> dict[int, float]:
        """Return terminal utilities for every seat in heuristic value space."""
        return {
            player_id: self.terminal_utility(state, player_id)
            for player_id in range(self.num_players)
        }

    # ------------------------------------------------------------------
    # Chance nodes (GDL: random)
    # ------------------------------------------------------------------

    def is_chance_node(self, state: State) -> bool:
        """True if the next transition is determined by Nature (randomness).

        Games with implicit chance (e.g. shuffled deck at init) may return
        False here while still being marked STOCHASTIC in game_type. Explicit
        chance nodes allow algorithms like ISMCTS to reason correctly about
        probabilities.
        """
        return False

    def chance_outcomes(self, state: State) -> list[tuple[Action, float]]:
        """Return (action, probability) pairs for a chance node.

        Only called when ``is_chance_node(state)`` is True.
        Probabilities must sum to 1.0.
        """
        return []

    def sample_chance_action(self, state: State, rng: _random.Random) -> Action:
        """Sample one exact chance action from ``chance_outcomes``.

        This is the hot-path equivalent of enumerating
        :meth:`chance_outcomes` and drawing from the returned distribution.
        Games with large explicit chance lists may override it with a
        cheaper exact sampler. The sampler must preserve the same
        distribution as ``chance_outcomes``; lossy chance bucketing belongs
        in :meth:`chance_outcomes_bucketed`, not here.
        """
        outcomes = self.chance_outcomes(state)
        if not outcomes:
            raise ValueError("sample_chance_action called with no outcomes")

        roll = rng.random()
        cumulative = 0.0
        for action, probability in outcomes:
            cumulative += probability
            if roll < cumulative:
                return action
        return outcomes[-1][0]

    def chance_outcomes_bucketed(self, state: State) -> list[tuple[Action, float]]:
        """Return a *bucketed* version of ``chance_outcomes``.

        Many games have chance outcomes that are indistinguishable from
        the heuristic's point of view (e.g. Schotten Totten's draw is
        value-dominated, Kingdomino's tile draw is (terrains, crowns)-
        dominated). Enumerating every physical outcome then multiplies
        the search by a constant factor that buys nothing.

        Contract:

        - Probabilities must sum to 1.0 (up to float tolerance), matching
          the unbucketed distribution.
        - The returned action list must be a subset of the actions in
          ``chance_outcomes(state)`` (each representative is a real
          outcome, never a synthesised one).
        - Default implementation forwards to ``chance_outcomes`` — games
          that don't benefit from bucketing keep exact expectimax.
        """
        return self.chance_outcomes(state)

    # ------------------------------------------------------------------
    # Observations (imperfect information)
    # ------------------------------------------------------------------

    def observation(self, state: State, player_id: int) -> Any:
        """Return what *player_id* can observe.

        For perfect-information games, returns the full state.
        For card games, hides opponents' hands and deck contents.
        """
        return state

    def observation_string(self, state: State, player_id: int) -> str:
        """Human-readable observation for *player_id*.

        Used by LLM agents to receive only the information their player
        would actually have access to.
        """
        return self.render_state(state)

    def observation_tensor(self, state: State, player_id: int) -> list[float]:
        """Numeric encoding of *player_id*'s observation for neural-network input.

        Returns a flat list of floats. The game defines the encoding scheme.
        Must be consistent: same observable state → same tensor.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement observation_tensor")

    # ------------------------------------------------------------------
    # Determinization (imperfect information → single sampled world)
    # ------------------------------------------------------------------

    def determinization_is_unique(self, state: State, player_id: int) -> bool:
        """Whether observable constraints prove exactly one complete hidden world."""
        return False

    def sample_determinization(
        self,
        state: State,
        player_id: int,
        rng: _random.Random | None = None,
    ) -> State:
        """Return a NEW state consistent with what *player_id* can see.

        Used by ``DeterminizationWrapper`` (and future ISMCTS) to prevent
        tree-search agents from reading hidden information that the seat
        at ``player_id`` would not have access to in real play.

        Semantics per ``game_type``:

        * ``PERFECT_INFORMATION`` — default implementation returns
          ``clone_state(state)`` unchanged, which is strictly correct.
        * ``IMPERFECT_INFORMATION`` — games MUST override this method to
          shuffle hidden fields (opponent hands, deck contents) while
          preserving every publicly-observable fact.

        Required invariants:
          1. ``current_player``, ``is_chance_node`` and ``is_terminal``
             must match between ``state`` and the returned state.
          2. ``legal_actions`` for ``player_id`` must return the same set.
          3. ``observation(state, player_id)`` must equal
             ``observation(returned_state, player_id)``.
        """
        if GameType.IMPERFECT_INFORMATION in self.game_type:
            raise NotImplementedError(
                f"{type(self).__name__} is IMPERFECT_INFORMATION but does "
                "not override sample_determinization. This is a CRITICAL "
                "correctness issue: without a per-game override, agents "
                "would see hidden information. See README § "
                "'Imperfect-Information Policy'."
            )
        return self.clone_state(state)

    def belief_model(self, state: State, player_id: int) -> Any:
        """Return a belief model for sampling worlds from *player_id*'s view.

        The default model is uniform over ``sample_determinization``.
        Imperfect-information games may override this to attach
        lightweight range weights, but callers do not need game-specific
        branches.
        """
        from engine.belief import UniformBeliefModel

        return UniformBeliefModel(self, state, player_id)

    def information_state_key(self, state: State, player_id: int) -> Any:
        """Hashable key for the public information state seen by *player_id*.

        Unlike ``state_key``, this must not encode hidden hand contents or
        deck order. The default hashes the public ``observation`` payload.
        Information-set search uses this key to merge sampled worlds that
        are indistinguishable to the acting player.
        """
        return _make_hashable(self.observation(state, player_id))

    def redact(self, state: State, player_id: int) -> State:
        """Return a state with hidden fields replaced by public-safe sentinels.

        Used primarily by tests to prove agents never read hidden state.
        Defaults to ``clone_state`` for perfect-information games.
        """
        return self.clone_state(state)

    # ------------------------------------------------------------------
    # Rollout policy hook (optional, per-game)
    # ------------------------------------------------------------------

    def default_rollout_policy(
        self,
    ) -> Callable[[Game, State, _random.Random], Action | None] | None:
        """Return a cheap game-specific rollout policy, or ``None``.

        When MCTS is constructed without an explicit ``rollout_policy`` it
        will call this hook and use the returned callable (if any) to pick
        actions during simulation. The returned policy is called as
        ``policy(game, state, rng)`` and must return a legal rollout action or
        ``None``. Returning ``None`` falls back to uniform-random rollout.
        """
        return None

    def state_key(self, state: State) -> Any | None:
        """Return a hashable fingerprint of *state*, or ``None``.

        Used by exact-state caches: MCTS tree reuse and alpha-beta
        transposition tables. This is not an information-state key.
        Imperfect-information games should leave this as ``None`` unless
        the key represents a fully known public state and cannot encode
        hidden hand contents, private cards, or deck order.

        Contract:
        - Must be deterministic and hashable.
        - Two exact states with identical future dynamics MUST return the
          same key.
        - Two exact states that differ anywhere that affects play MUST
          return different keys.
        - ``None`` (the default) disables tree reuse.
        """
        return None

    def transposition_action_to_canonical(self, state: State, action: Action) -> Action:
        """Map a local action into the orientation used by ``state_key``."""
        return action

    def tree_reuse_key(self, state: State) -> Any | None:
        """Orientation-preserving key for promoting an existing search subtree."""
        return self.state_key(state)

    def transposition_action_from_canonical(self, state: State, action: Action) -> Action:
        """Map a cached canonical action back into the local orientation."""
        return action

    def recommended_mcts_truncation(self) -> int:
        """Default truncation depth for MCTS rollouts on this game.

        ``0`` = play to terminal (classic MCTS). Override to a positive
        value when random-to-terminal rollouts are slow or noisy relative
        to the heuristic signal.
        """
        return 0

    def mcts_rollout_extension(self, state: State, base_depth: int) -> int:
        """Extra rollout plies needed to stop at a meaningful boundary.

        Called once when a truncated rollout first reaches ``base_depth``.
        The default keeps the exact fixed-depth behavior. Games may return a
        small non-negative extension for forced, tactical, or administrative
        phases; this changes search evaluation only, never legal game flow.
        """
        return 0

    def recommended_alphabeta_depth(self) -> int:
        """Default AlphaBeta search depth for this game.

        The base value is deliberately conservative. Games with small,
        deterministic branching factors can override this upward; games with
        expensive chance layers can override downward. This is a safe default
        for factories; callers can still override per benchmark.
        """
        return ALPHABETA_DEFAULT_DEPTH

    def recommended_progressive_widening(self) -> bool:
        """Whether search should widen large decision nodes incrementally."""
        return False

    def recommended_maxn_beam_width(self) -> int:
        """Recursive beam width for general-sum MaxN; ``0`` keeps exact MaxN."""
        return 0

    # ------------------------------------------------------------------
    # Action encoding (for RL / neural network agents)
    # ------------------------------------------------------------------

    @property
    def num_distinct_actions(self) -> int:
        """Size of the global action space.

        Every legal action in any state must map to an integer in
        ``[0, num_distinct_actions)``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement num_distinct_actions")

    def action_encoder(self, state: State) -> Callable[[Action], int]:
        """Encode a batch at this position. Discard before mutating state."""
        return lambda action: self.action_to_int(state, action)

    def action_to_int(self, state: State, action: Action) -> int:
        """Encode *action* as an integer in ``[0, num_distinct_actions)``."""
        raise NotImplementedError(f"{type(self).__name__} does not implement action_to_int")

    def int_to_action(self, state: State, action_int: int) -> Action | None:
        """Decode an integer back to a game action.

        Returns None if the integer does not correspond to a valid action
        in the current state.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement int_to_action")

    def legal_actions_mask(self, state: State) -> list[int]:
        """Binary mask over the global action space. 1 = legal, 0 = illegal."""
        mask = [0] * self.num_distinct_actions
        for a in self.legal_actions(state):
            mask[self.action_to_int(state, a)] = 1
        return mask

    # ------------------------------------------------------------------
    # Evaluation helpers (optional overrides)
    # ------------------------------------------------------------------

    def heuristic(self, state: State, player_id: int) -> float:
        """Optional heuristic evaluation for non-terminal states.

        Returns a float in :attr:`HEURISTIC_RANGE` from *player_id*'s
        perspective (default interval ``[-1, 1]``).
        """
        return 0.0

    def heuristic_fast(self, state: State, player_id: int) -> float:
        """Cheaper variant of :meth:`heuristic` used as a search leaf evaluator.

        Tree searches evaluate 10 000s – 100 000s of leaves per decision,
        so any per-leaf cost dominates wall time. Override this hook to
        return a ranking-preserving approximation that drops expensive
        terms. The default forwards to :meth:`heuristic`.
        """
        return self.heuristic(state, player_id)

    def heuristic_agent_value(
        self,
        state: State,
        player_id: int,
        evaluator: Any | None = None,
    ) -> float:
        """Return the state value used by ``HeuristicAgent`` after a move.

        Terminal and non-terminal states share the heuristic ``[-1, 1]`` value
        domain. Games with expensive terminal
        checks may override this to avoid repeating work inside their own
        heuristic implementation.
        """
        if self.is_terminal(state):
            return self.terminal_utility(state, player_id)
        if evaluator is not None:
            return float(evaluator(self, state, player_id))
        return self.heuristic(state, player_id)

    def heuristic_action_score(
        self,
        state: State,
        player_id: int,
        action: Action,
        evaluator: Any | None,
        action_context: Any,
    ) -> float | None:
        """Optionally score one heuristic candidate action in a custom way.

        ``HeuristicAgent`` calls this before the generic apply/evaluate/undo
        loop. Returning a float means the game handled the complete candidate
        scoring, including any temporary state mutation and action-local
        heuristic adjustment. Returning ``None`` falls back to the generic path.
        """
        return None

    def action_heuristic(
        self,
        state: State,
        player_id: int,
        action: Action,
        value_after_action: float,
    ) -> float:
        """Adjust a greedy action score with action-local guidance.

        ``HeuristicAgent`` first applies ``action`` and computes the regular
        state heuristic on the child state. Games can override this hook to add
        cheap action-level penalties or bonuses using the original state. The
        default is inert so existing games keep their old heuristic behavior.
        """
        return value_after_action

    def action_heuristic_context(
        self,
        state: State,
        player_id: int,
        actions: list[Action],
    ) -> Any | None:
        """Optional per-root context for fast action-local scoring.

        ``HeuristicAgent`` and single-player AlphaBeta call this once before
        evaluating sibling actions. Games can precompute information from the original state and
        then consume it in :meth:`action_heuristic_from_context` while the
        candidate child state is still applied.
        """
        return None

    def action_heuristic_from_context(
        self,
        state_after_action: State,
        player_id: int,
        action: Action,
        value_after_action: float,
        context: Any,
    ) -> float | None:
        """Adjust an action score while the candidate child is applied.

        Return ``None`` to fall back to :meth:`action_heuristic` after undo.
        """
        return None

    def terminal_reason(self, state: State) -> str | None:
        """Return a compact terminal reason for experiment reporting.

        Games with domain-specific loss modes can override this to expose
        distinctions such as repeated positions, no legal moves, or puzzle
        completion. The default deliberately stays generic.
        """
        return "terminal" if self.is_terminal(state) else None

    def state_metrics(self, state: State) -> dict[str, Any]:
        """Return compact numeric state metrics for experiment scoring.

        This hook is intentionally optional. Tuners can use it as a
        loss/abort tie-breaker without retaining full mutable states in
        match results.
        """
        return {}

    def search_leaf_rewards(self, state: State) -> dict[int, float] | None:
        """Optional fast reward estimate for guided search leaves.

        Returning ``None`` asks generic search guidance to evaluate
        ``heuristic_fast`` independently for each player. Games with a
        cheaper shared computation, such as two-player zero-sum evaluators,
        can override this hook.
        """
        return None

    def policy_priors(
        self,
        state: State,
        player_id: int,
        actions: list[Action],
    ) -> dict[Action, float]:
        """Return normalized policy priors for legal ``actions``.

        Used by PUCT-style search guidance. Values must be derived only
        from information available to ``player_id``. Defaults to uniform
        priors so games opt in only when they have a cheap,
        legal-information-only action preference.
        """
        if not actions:
            return {}
        p = 1.0 / len(actions)
        return {action: p for action in actions}

    def forced_action(
        self,
        state: State,
        player_id: int,
        actions: list[Action],
    ) -> Action | None:
        """Return a tactically forced action, or ``None``.

        Search agents may use this as a cheap early exit before spending
        simulations on positions with an unambiguous immediate tactic. The
        default is deliberately inert; games that override it must only use
        information available to ``player_id`` and must return one of
        ``actions``.
        """
        return None

    def search_actions(
        self,
        state: State,
        player_id: int,
        actions: list[Action],
    ) -> list[Action]:
        """Return an optional search-only subset of legal ``actions``.

        This hook is used only by explicit pruned search profiles. It must not
        redefine the game's rules: every returned action must be present in
        ``actions`` and callers fall back to the full legal set if the result
        is empty. The default preserves full legal action coverage.
        """
        return list(actions)

    def search_action_equivalence_key(
        self,
        state: State,
        player_id: int,
        action: Action,
    ) -> Any:
        """Exact future-dynamics key used to merge equivalent search moves."""
        return action

    def equivalent_search_actions(
        self,
        state: State,
        player_id: int,
        actions: list[Action],
    ) -> list[Action]:
        """Keep one representative per exact action-equivalence class."""
        representatives: list[Action] = []
        keys: set[Any] = set()
        for action in actions:
            key = self.search_action_equivalence_key(state, player_id, action)
            if key in keys:
                continue
            keys.add(key)
            representatives.append(action)
        return representatives

    @staticmethod
    def move_ordering(
        game: Game,
        state: Any,
        actions: list[Any],
    ) -> list[Any]:
        """Order ``actions`` to improve alpha-beta pruning efficiency.

        Kept as a ``@staticmethod`` so every call site uses the same
        ``ordering(game, state, actions)`` signature whether or not the
        game provides an override.
        """
        return actions

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def render_state(self, state: State) -> str:
        """Return a human-readable string representation of the state."""
        return repr(state)

    def render_action(self, action: Action) -> str:
        """Return a human-readable string for an action."""
        return repr(action)

    # ------------------------------------------------------------------
    # Serialization (for LLM agents)
    # ------------------------------------------------------------------

    def serialize_state(self, state: State) -> str:
        """Serialize state to a string suitable for LLM prompts."""
        return self.render_state(state)

    def parse_action(self, state: State, text: str) -> Action | None:
        """Parse an action from a text string (e.g. LLM output)."""
        return None


__all__ = ["Game"]
