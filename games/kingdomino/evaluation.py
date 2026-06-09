"""
Heuristic evaluation for Kingdomino.

Provides a multi-component evaluator compatible with the framework's
generic minimax/alphabeta search.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from engine.game import Game
from games.kingdomino.board import Board
from games.kingdomino.scoring import find_domains
from games.kingdomino.state import KingdominoState

DEFAULT_WEIGHTS: Dict[str, float] = {
    "current_score": 0.50,
    "domain_potential": 0.25,
    "crown_density": 0.10,
    "expansion": 0.10,
    "completion": 0.05,
}


def evaluate(
    game: Game,
    state: Any,
    player_id: int,
    weights: Optional[Dict[str, float]] = None,
) -> float:
    """Evaluate a Kingdomino state from *player_id*'s perspective.

    Returns a float in [-1, 1]. Designed as a pluggable evaluator for
    the generic search algorithms.
    """
    s: KingdominoState = state
    if s.is_over:
        scores = s.get_scores()
        all_totals = {pid: d["total"] for pid, d in scores.items()}
        best = max(all_totals.values())
        if best == 0:
            return 0.0
        my = all_totals.get(player_id, 0)
        if my == best:
            n_winners = sum(1 for v in all_totals.values() if v == best)
            return 1.0 if n_winners == 1 else 0.5
        return -1.0

    w = weights or DEFAULT_WEIGHTS
    # Gather per-player board evaluations
    evals = {}
    for p in s.players:
        evals[p.player_id] = _evaluate_board(p.board)

    my_ev = evals[player_id]
    opp_evs = [v for k, v in evals.items() if k != player_id]
    avg_opp = {
        key: sum(o[key] for o in opp_evs) / len(opp_evs) if opp_evs else 0.0
        for key in my_ev
    }

    score = 0.0
    for key, weight in w.items():
        diff = my_ev.get(key, 0.0) - avg_opp.get(key, 0.0)
        score += weight * diff

    return max(-1.0, min(1.0, score))


def _evaluate_board(board: Board) -> Dict[str, float]:
    """Compute normalized evaluation components for a single board."""
    domains = find_domains(board)
    raw_score = sum(d[3] for d in domains)
    max_possible = 100.0

    potential = 0.0
    total_crowns = 0
    total_cells = 0
    for _, size, crowns, _ in domains:
        total_crowns += crowns
        total_cells += size
        if crowns > 0 and size < 6:
            growth = min(3, 6 - size)
            potential += growth * crowns * 0.5
        elif crowns == 0 and size >= 3:
            potential += size * 0.3

    expansion = (len(board.grid) - 1) / 24.0  # -1 for castle, max ~24 tiles
    crown_density = total_crowns / max(1, total_cells)
    completion = 1.0 if board.is_complete else 0.5

    return {
        "current_score": raw_score / max_possible,
        "domain_potential": potential / max_possible,
        "crown_density": crown_density,
        "expansion": expansion,
        "completion": completion,
    }
