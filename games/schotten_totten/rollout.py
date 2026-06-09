"""Heuristic rollout policy for Schotten Totten MCTS.

Why a game-specific rollout exists here
---------------------------------------
Uniform-random rollout is a bad fit for Schotten Totten because:

* Terminals require CLAIMs (3-adjacent or 5-total). A fully-random
  policy claims only when claim detection happens to surface a CLAIM in
  ``legal_moves``, which is rare; rollouts rarely reach terminal and
  the default ``max_rollout_depth`` cap returns the neutral 0.5 reward.
* With a ~60-way action set and ~50-way chance node after every play,
  even 1 000 iterations give essentially constant value to every root
  action. UCT degenerates to pure exploration.

The policy below is deliberately cheap (O(hand × open_frontiers)) and
biased but **not exploratory-dead**: with probability ε we pick a random
PLAY so the tree can still discover surprising lines.

RULES FOR PER-GAME ROLLOUT POLICIES
-----------------------------------
This file is invoked only through ``SchottenTottenGame.default_rollout_policy``.
Any per-game rollout policy MUST:

1. Take (game, state, rng) and return an action in ``game.legal_actions_rollout(state)``.
2. Never mutate the state (the caller applies the chosen action).
3. Never add new legal actions, change transition rules, or rely on
   state fields that aren't part of the public game API.
4. Be cheap enough that the total rollout cost stays competitive with
   uniform-random rollout.

Breaking any of these rules risks making MCTS incorrect for this game
and — because rollout policies are game-specific — has zero effect on
other games.
"""

from __future__ import annotations

import random
from typing import Any

from games.schotten_totten.evaluation import _card_synergy, _card_synergy_after_add
from games.schotten_totten.state import SchottenTottenState

EPSILON = 0.15  # probability of picking uniformly at random among top-3 PLAYs
OpenSide = tuple[int, tuple[Any, ...], float, int, int, float, float]


def heuristic_rollout_policy(
    game: Any, state: SchottenTottenState, rng: random.Random
) -> Any:
    """Pick a rollout action for Schotten Totten.

    Strategy:
      1. Claim-probe (fast): scan frontiers for sides where *my* side is
         full and unclaimed. Only if at least one such candidate exists
         do we compute ``public_unrevealed_pool`` and run the
         (combinatorial) ``can_be_claimed_by`` check — otherwise we skip
         the whole claim pipeline. Return the first claimable frontier.
      2. Otherwise, score each legal PLAY by Δ-synergy on its target
         frontier. With probability ε pick uniformly among the top-3;
         otherwise pick the top.

    Why this shape, and not ``state.legal_moves()``
    -----------------------------------------------
    The previous implementation called ``state.legal_moves()`` at every
    rollout step. ``legal_moves`` *always* allocates the 54-card
    ``public_unrevealed_pool`` (~45 fresh ``ClanCard`` objects) to
    resolve CLAIM legality, even on the majority of rollout steps where
    no side is actually full. Profiling (see ``PROFILER.md`` session 3,
    regression 2) showed this was the dominant MCTS cost: 57 % of the
    wall time was in ``legal_moves`` → ``public_unrevealed_pool`` +
    ``_opponent_cannot_win``. By gating the pool allocation behind the
    trivial ``is_full`` check we recover the session-2
    ``MCTS-ST-ROLLOUT`` speedup (1.3-1.5×) *while still emitting CLAIMs*
    — the correctness requirement that forced the previous revert.
    """
    pid = state.current_player_id
    opp = 1 - pid
    frontiers = state.frontiers

    if state._claim_pending:
        claim = state.first_claimable_frontier(pid)
        if claim is not None:
            return ("CLAIM", claim)
        return ("PASS_CLAIM",)

    my_pressure, opp_pressure, _, _ = state.adjacent_claim_pressure(pid)

    hand = state.hands[pid]
    open_sides: list[OpenSide] = []
    for fi, frontier in enumerate(frontiers):
        if frontier.claimed_by is not None:
            continue
        side = frontier.sides[pid]
        if side._full:
            continue
        old_key = side.get_key()
        open_sides.append((
            fi,
            old_key,
            _card_synergy(old_key),
            len(side.cards),
            len(frontier.sides[opp].cards),
            my_pressure[fi],
            opp_pressure[fi],
        ))

    top1_score = top2_score = top3_score = float("-inf")
    top1_ci = top1_fi = top2_ci = top2_fi = top3_ci = top3_fi = -1
    top_count = 0

    for ci, card in enumerate(hand):
        card_key = (card.value, card.color)
        card_value = card.value / 9.0
        for fi, old_key, base_synergy, fill, opp_fill, my_press, opp_press in open_sides:
            delta = _card_synergy_after_add(old_key, card_key) - base_synergy
            score = 1.8 * delta + 0.25 * card_value + 0.35 * fill
            if fill == 2:
                score += 1.2 + max(0.0, delta)
            if opp_fill == 2:
                score += 1.4 + 0.8 * opp_press
            score += 1.1 * my_press + 1.2 * opp_press

            if top_count == 0 or score > top1_score:
                top3_score, top3_ci, top3_fi = top2_score, top2_ci, top2_fi
                top2_score, top2_ci, top2_fi = top1_score, top1_ci, top1_fi
                top1_score, top1_ci, top1_fi = score, ci, fi
            elif top_count == 1 or score > top2_score:
                top3_score, top3_ci, top3_fi = top2_score, top2_ci, top2_fi
                top2_score, top2_ci, top2_fi = score, ci, fi
            elif top_count == 2 or score > top3_score:
                top3_score, top3_ci, top3_fi = score, ci, fi
            top_count += 1

    if top_count == 0:
        actions = game.legal_actions_rollout(state)
        claims = [action for action in actions if action[0] == "CLAIM"]
        if claims:
            return claims[0]
        if ("PASS_CLAIM",) in actions:
            return ("PASS_CLAIM",)
        return None
    if top_count == 1 or rng.random() >= EPSILON:
        return ("PLAY", top1_ci, top1_fi)

    pick = rng.randrange(min(3, top_count))
    if pick == 0:
        return ("PLAY", top1_ci, top1_fi)
    if pick == 1:
        return ("PLAY", top2_ci, top2_fi)
    return ("PLAY", top3_ci, top3_fi)
