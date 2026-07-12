"""Shared numerical constants for search algorithms.

Centralising these values in one place avoids silent drift between
call sites (e.g. ``MCTSSearch`` vs. ``MCTSAgent``) and makes the
tuning surface of the framework easy to discover. Each constant has
the rationale for its current value attached.

Consumers should import the named constant rather than redeclaring the
literal inline — magic numbers were a recurring source of tech debt in
earlier refactoring sessions (see ``REFACTOR.md`` §1).
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# MCTS / UCB1
# ---------------------------------------------------------------------------

#: UCB1 exploration constant. ``sqrt(2)`` is the textbook default
#: (Kocsis & Szepesvári 2006) and is used by every framework-level
#: MCTS construction unless a caller overrides it explicitly.
UCB_EXPLORATION_DEFAULT: float = math.sqrt(2.0)

#: Hard cap on the number of steps a single MCTS rollout may take.
#: This is a safety net for games that could otherwise get stuck in
#: pathological state loops during random simulation; it is unrelated
#: to ``rollout_truncation_depth`` (which is a deliberate heuristic
#: cut, not a safety cap). The value is generous enough to reach
#: terminal on every real game (Kingdomino ≤ ~70 plies, Odin ≤ ~120
#: across rounds) while bounding worst-case wall time.
MCTS_ROLLOUT_SAFETY_CAP: int = 200

#: Default game-agnostic truncation depth suggested for
#: ``recommended_mcts_truncation`` overrides. Empirically the sweet
#: spot on Kingdomino (1.46× speedup, no win-rate loss) and Odin
#: (2.7× speedup, no win-rate loss) — see PROFILER.md. Games whose
#: random-rollouts are already short (Schotten Totten with its
#: heuristic policy reaches terminal in ~20 plies) should leave the
#: default at 0.
MCTS_TRUNCATION_DEFAULT: int = 30

#: Public fast-search presets target batch generation rather than maximum
#: per-move strength. A wall-clock contract keeps latency stable when one
#: game's simulation is much more expensive than another's.
FAST_SEARCH_TIME_LIMIT_SEC: float = 0.025


# ---------------------------------------------------------------------------
# Expectimax / Star1 pruning
# ---------------------------------------------------------------------------

#: Probability threshold below which Star1 pruning skips its bound
#: checks. Floating-point summation of chance probabilities that
#: started out exactly 1.0 rarely drifts more than a few ULPs; this
#: epsilon guards against dividing by / multiplying with tiny
#: residuals that would otherwise produce nonsensical bounds.
STAR1_PROB_EPS: float = 1e-12

#: Default lower bound on heuristic values. Every framework heuristic
#: returns values in ``[-1, 1]``; Star1 pruning uses these as
#: optimistic / pessimistic continuation bounds at chance nodes.
HEURISTIC_VALUE_MIN: float = -1.0

#: Default upper bound on heuristic values (see ``HEURISTIC_VALUE_MIN``).
HEURISTIC_VALUE_MAX: float = 1.0


# ---------------------------------------------------------------------------
# Rollout reward remapping
# ---------------------------------------------------------------------------

#: Midpoint of the ``[0, 1]`` reward range used by ``game.rewards`` and
#: by MCTS backups. A heuristic value of 0 (neutral) maps to 0.5 (draw).
_REWARD_MID: float = 0.5
_REWARD_SPAN: float = 0.5


def heuristic_to_reward(h: float) -> float:
    """Remap a heuristic score in ``[-1, 1]`` to the ``[0, 1]`` reward scale.

    MCTS truncated rollouts use this to turn a mid-game heuristic
    evaluation into a backup-compatible reward: ``-1 → 0`` (loss),
    ``0 → 0.5`` (draw / neutral), ``+1 → 1.0`` (win). This matches the
    convention used by ``game.rewards()`` so backpropagation does not
    need to special-case truncated vs. terminal rollouts.
    """
    return _REWARD_MID + _REWARD_SPAN * h


# ---------------------------------------------------------------------------
# AlphaBeta / Minimax depth recommendations
# ---------------------------------------------------------------------------

#: Generic AlphaBeta search depth used when the game has no explicit
#: recommendation. 3 is deep enough to be non-trivial without
#: blowing up chance-heavy branching factors.
ALPHABETA_DEFAULT_DEPTH: int = 3

#: Per-game-key AlphaBeta depth recommendations used only by string-based
#: callers that do not yet hold a ``Game`` instance. Instance-based callers
#: should use ``Game.recommended_alphabeta_depth()``.
ALPHABETA_DEPTH_BY_GAME: dict[str, int] = {
    "four_in_a_row": 5,
    "schotten_totten": 2,
    "kingdomino": 3,
    "odin": 3,
    "solitaire": 3,
}
