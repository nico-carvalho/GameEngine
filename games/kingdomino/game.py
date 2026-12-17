"""
Kingdomino: Game interface implementation.

Wraps the Kingdomino state into the generic Game ABC.

GDL classification:
    SEQUENTIAL | IMPERFECT_INFORMATION | STOCHASTIC | GENERAL_SUM
    (placed tiles are public; removed tiles and future draw order are hidden)

Action encoding (681 total):
    SELECT: slot_idx                            [0, 3]
    PLACE:  4 + (x+6)*13*4 + (y+6)*4 + rot     [4, 679]
    DISCARD: 680
"""

from __future__ import annotations

import math
import random as _random
from collections.abc import Callable
from typing import Any

from algorithms.constants import heuristic_to_reward
from engine.game import Game, GameType, bucket_outcomes
from games.kingdomino.scoring import kingdomino_ranking_key, kingdomino_winners
from games.kingdomino.state import KingdominoState, Move, Phase
from games.kingdomino.tiles import ROTATION_DATA, Terrain, make_all_tiles

_COORD_RANGE = 13  # [-6, 6] inclusive
_COORD_OFFSET = 6
_NUM_ROTATIONS = 4
_NUM_SELECT = 4
_NUM_PLACE = _COORD_RANGE * _COORD_RANGE * _NUM_ROTATIONS  # 676
_NUM_ACTIONS = _NUM_SELECT + _NUM_PLACE + 1  # 681

_NUM_TERRAINS = len(Terrain)  # 7 including CASTLE


class KingdominoGame(Game[KingdominoState, Move]):
    """Kingdomino: a 2-4 player tile-drafting kingdom-building game.

    Players take turns selecting domino tiles from a shared draft,
    then placing them in their kingdom. Scoring is based on connected
    terrain domains multiplied by crowns.
    """

    rules_version = 3
    observation_version = 4
    action_codec_version = 1

    def __init__(
        self,
        num_players: int = 2,
        seed: int | None = None,
        board_size: int = 5,
    ) -> None:
        if board_size not in (5, 7) or (board_size == 7 and num_players != 2):
            raise ValueError("Kingdomino supports 5x5, or 7x7 Mighty Duel with two players")
        self._num_players = num_players
        self._seed = seed
        self._board_size = board_size

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "Kingdomino"

    @property
    def board_size(self) -> int:
        return self._board_size

    @property
    def num_players(self) -> int:
        return self._num_players

    @property
    def min_players(self) -> int:
        return 2

    @property
    def max_players(self) -> int:
        return 4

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
        return 500

    # ------------------------------------------------------------------
    # State lifecycle
    # ------------------------------------------------------------------

    def initial_state(self) -> KingdominoState:
        return KingdominoState(
            num_players=self._num_players,
            seed=self._seed,
            board_size=self._board_size,
        )

    def clone_state(self, state: KingdominoState) -> KingdominoState:
        return state.copy()

    def initial_state_for_seed(self, seed: int) -> KingdominoState:
        return KingdominoState(
            num_players=self._num_players, seed=seed, board_size=self._board_size
        )

    def current_player(self, state: KingdominoState) -> int:
        return state.current_player_id()

    def legal_actions(self, state: KingdominoState) -> list[Move]:
        return state.legal_moves()

    def default_rollout_policy(
        self,
    ) -> Callable[[Game, KingdominoState, _random.Random], Move | None] | None:
        from games.kingdomino.rollout import heuristic_rollout_policy

        return heuristic_rollout_policy

    def apply_action(self, state: KingdominoState, action: Move) -> Any:
        return state.apply_move(action)

    def undo_action(self, state: KingdominoState, undo_token: Any) -> None:
        state.undo_move(undo_token)

    def is_terminal(self, state: KingdominoState) -> bool:
        return state.is_over

    def rewards(self, state: KingdominoState) -> dict[int, float]:
        if not state.is_over:
            return {i: 0.0 for i in range(self._num_players)}

        scores = state.get_scores()
        winners = kingdomino_winners(scores)
        winner_reward = 1.0 if len(winners) == 1 else 0.5
        return {
            player: winner_reward if player in winners else 0.0
            for player in range(self._num_players)
        }

    def state_metrics(self, state: KingdominoState) -> dict[str, Any]:
        """Expose terminal score diagnostics separately from win rewards."""
        if not state.is_over:
            return {}
        scores = state.get_scores()
        winners = kingdomino_winners(scores)
        totals = {player: int(score["total"]) for player, score in scores.items()}
        return {
            "winner_ids": list(winners),
            "score_by_player": totals,
            "score_margin_by_player": {
                player: total
                - max(
                    (other for opponent, other in totals.items() if opponent != player), default=0
                )
                for player, total in totals.items()
            },
            "largest_territory_by_player": {
                player: kingdomino_ranking_key(score)[1] for player, score in scores.items()
            },
            "crowns_by_player": {
                player: kingdomino_ranking_key(score)[2] for player, score in scores.items()
            },
        }

    def heuristic(self, state: KingdominoState, player_id: int) -> float:
        from games.kingdomino.evaluation import evaluate

        return evaluate(self, state, player_id)

    def action_heuristic_context(
        self,
        state: KingdominoState,
        player_id: int,
        actions: list[Move],
    ) -> Any:
        if state.phase != Phase.DRAFT:
            return None
        # Keep king ownership, pending tiles and draft timing on a scratch state.
        # Future hidden tiles are neither sampled nor used by this estimate.
        return {"draft_scratch": state.copy(), "player_id": player_id}

    def heuristic_action_score(
        self,
        state: KingdominoState,
        player_id: int,
        action: Move,
        evaluator: Callable | None = None,
        action_context: Any = None,
    ) -> float | None:
        """Value SELECT by its best placement on the actor's current public board.

        This local estimate does not price future pick order or jointly place
        pending tiles (including the second king's tile). No-current-fit is a
        current discard estimate, not a claim about the board at placement time.
        Non-draft actions retain the existing apply/evaluate/undo policy.
        """
        if action[0] != "SELECT" or state.phase != Phase.DRAFT:
            return None
        scratch = action_context["draft_scratch"] if action_context is not None else state.copy()
        board = scratch.players[player_id].board
        tile = state.draft_slots[action[1]].tile
        placements = board.valid_placements(tile)
        best = float("-inf")
        try:
            for placement in placements or [None]:
                candidate_board = board.copy()
                scratch.players[player_id].board = candidate_board
                if placement is None:
                    candidate_board.discard_tile(tile)
                else:
                    x, y, rotation = placement
                    candidate_board.place_tile(tile.at_rotation(rotation), x, y)
                score = float(self.heuristic_agent_value(scratch, player_id, evaluator))
                if not math.isfinite(score):
                    raise ValueError("Kingdomino draft evaluator must return a finite score")
                best = max(best, score)
        finally:
            scratch.players[player_id].board = board
        return best

    def recommended_progressive_widening(self) -> bool:
        return True

    def recommended_maxn_beam_width(self) -> int:
        return 12

    def search_action_equivalence_key(
        self,
        state: KingdominoState,
        player_id: int,
        action: Move,
    ) -> Any:
        if action[0] != "PLACE" or state.phase != Phase.PLACEMENT:
            return action
        pid, tile = state.placement_queue[state.placement_idx]
        if pid != player_id:
            return action
        _, x, y, rotation = action
        swap, dx, dy = ROTATION_DATA[rotation % 4]
        h0 = tile.right if swap else tile.left
        h1 = tile.left if swap else tile.right
        board = state.players[pid].board
        new_cells = (
            (x, y, int(h0.terrain), h0.crowns),
            (x + dx, y + dy, int(h1.terrain), h1.crowns),
        )

        def variants(cx: int, cy: int) -> tuple[tuple[int, int], ...]:
            return (
                (cx, cy),
                (-cx, cy),
                (cx, -cy),
                (-cx, -cy),
                (cy, cx),
                (-cy, cx),
                (cy, -cx),
                (-cy, -cx),
            )

        transformed = []
        for index in board.symmetry_indices():
            cells = []
            for cx, cy, terrain, crowns in new_cells:
                tx, ty = variants(cx, cy)[index]
                cells.append((tx, ty, terrain, crowns))
            transformed.append(tuple(sorted(cells)))
        return ("PLACE_EQ", min(transformed))

    def search_leaf_rewards(self, state: KingdominoState) -> dict[int, float]:
        if state.is_over:
            return self.rewards(state)
        return {
            pid: heuristic_to_reward(self.heuristic_fast(state, pid))
            for pid in range(self.num_players)
        }

    def mcts_rollout_extension(self, state: KingdominoState, base_depth: int) -> int:
        del base_depth
        if state.phase == Phase.DRAWING_TILES:
            return max(0, state._tiles_needed - len(state._drawn_tiles))
        if state.phase == Phase.PLACEMENT:
            remaining = len(state.placement_queue) - state.placement_idx
            return min(2, max(0, remaining))
        return 0

    @staticmethod
    def move_ordering(game: Game, state: KingdominoState, actions: list[Move]) -> list[Move]:
        """Order moves for better alpha-beta pruning.

        SELECT: higher tile_id first (higher tiles tend to have more crowns).
        PLACE: prefer positions closer to castle (center), then by rotation.
        DISCARD always last.
        """
        selects = []
        places = []
        discards = []
        for a in actions:
            if a[0] == "SELECT":
                selects.append(a)
            elif a[0] == "PLACE":
                places.append(a)
            else:
                discards.append(a)

        if selects:
            slots = state.draft_slots
            selects.sort(key=lambda m: -slots[m[1]].tile.tile_id)

        if places and state.phase == Phase.PLACEMENT:
            pid, tile = state.placement_queue[state.placement_idx]
            board = state.players[pid].board
            places.sort(
                key=lambda m: (
                    -board.placement_quality(tile, m[1], m[2], m[3]),
                    abs(m[1]) + abs(m[2]),
                    m[3],
                )
            )
        elif places:
            places.sort(key=lambda m: (abs(m[1]) + abs(m[2]), m[3]))

        return selects + places + discards

    # ------------------------------------------------------------------
    # Chance nodes (GDL: random â€” tile draws)
    # ------------------------------------------------------------------

    def is_chance_node(self, state: KingdominoState) -> bool:
        return state.phase == Phase.DRAWING_TILES

    def state_key(self, state: KingdominoState) -> tuple:
        """Hashable fingerprint used by MCTS tree reuse.

        This exact-world key is used only inside one determinization. We pack
        every field that influences future play into a nested tuple:
        phase / turn / draft state, remaining tile-stack ids, draft slot
        status, and each player's placed board (position â†’ terrain,
        crowns, tile_id).

        Board cells are sorted by coordinate so two boards that reached
        the same placement via different action orders produce the same
        key. ``tile_id`` discriminates between tiles with identical
        (terrain, crowns) halves â€” necessary because two different tiles
        with the same ``(terrain, crowns)`` pair can still lead to
        different draft orders next round.
        """
        return (
            state.phase,
            state.turn,
            state.pick_idx,
            state.placement_idx,
            tuple(state.pick_order),
            tuple(state.placement_queue),
            tuple(t.tile_id for t in state.tile_stack),
            tuple(sorted(t.tile_id for t in state._drawn_tiles)),
            state._tiles_needed,
            tuple((sl.tile.tile_id, sl.selected_by) for sl in state.draft_slots),
            tuple(tuple(p.board.discarded_tiles) for p in state.players),
            tuple(
                tuple(
                    (xy[0], xy[1], cell.half.terrain, cell.half.crowns, cell.tile_id)
                    for xy, cell in sorted(p.board.grid.items())
                )
                for p in state.players
            ),
        )

    def information_state_key(self, state: KingdominoState, player_id: int) -> tuple:
        """Compact observable key for IS-PUCT.

        Future tile-stack order is chance, so this key mirrors the public
        observation shape: stack size, current draft/placement state, and all
        visible boards. It avoids the generic recursive observation hasher in
        IS-PUCT hot paths.
        """

        return (
            state.phase,
            state.turn,
            state.pick_idx,
            state.placement_idx,
            tuple(state.pick_order),
            tuple((pid, tile.tile_id) for pid, tile in state.placement_queue),
            len(state.tile_stack),
            state._tiles_needed,
            tuple(tile.tile_id for tile in state._drawn_tiles),
            tuple((slot.tile.tile_id, slot.selected_by) for slot in state.draft_slots),
            tuple(tuple(p.board.discarded_tiles) for p in state.players),
            tuple(
                tuple(
                    (
                        xy[0],
                        xy[1],
                        cell.half.terrain,
                        cell.half.crowns,
                        cell.tile_id,
                    )
                    for xy, cell in sorted(player.board.grid.items())
                )
                for player in state.players
            ),
        )

    def recommended_mcts_truncation(self) -> int:
        """Truncate rollouts after 30 steps + fall back to ``heuristic``.

        Kingdomino rollouts are long (13 rounds Ã— num_players picks Ã— a
        place + discard step each = 50+ actions) and the uniform-random
        rollout gives very noisy score differentials at terminal
        because random placements score close to 0 regardless of draft
        choice. ``heuristic`` based on partial ``find_domains`` already
        correlates well with final score, so 30 steps + heuristic is
        both faster (~1.5Ã— on 300-iteration MCTS) and gives a smoother
        signal than 50-step random playouts.
        """
        return 30

    def chance_outcomes(self, state: KingdominoState) -> list:
        stack = state.tile_stack
        n = len(stack)
        if n == 0:
            return []
        prob = 1.0 / n
        return [(("DRAW_TILE", tile), prob) for tile in stack]

    def chance_outcomes_bucketed(self, state: KingdominoState) -> list:
        """Approximate tile draws by (terrain_pair, total_crowns).

        This is an approximation: crown side affects connected-domain scoring,
        and tile identity affects subsequent draft order. Equal terrain pairs
        and crown totals do not imply equal downstream values.

        Keying by ``(sorted(left.terrain, right.terrain), total_crowns)``
        collapses duplicate tile types â€” e.g. the four
        ``forest/forest, 0 crowns`` tiles in the starter set merge into a
        single bucket with probability 4/n. For a full 48-tile stack the
        48 outcomes reduce to ~20 buckets (2.4Ã— reduction); mid-round
        stacks collapse further.

        Crown-side placement and tile-id draft ordering are lost. Stable
        search defaults use ``chance_outcomes``; this hook is only for
        explicitly approximate profiles.
        """

        def _tile_key(action: Any) -> Any:
            tile = action[1]
            lt = tile.left.terrain
            rt = tile.right.terrain
            return (
                min(lt, rt),
                max(lt, rt),
                tile.left.crowns + tile.right.crowns,
            )

        return bucket_outcomes(self.chance_outcomes(state), key=_tile_key)

    def sample_determinization(
        self,
        state: KingdominoState,
        player_id: int,
        rng: _random.Random | None = None,
    ) -> KingdominoState:
        """Resample the hidden future stack while preserving public history."""
        del player_id  # Public information is shared by all seats.
        rng = rng or _random.Random()
        world = state.copy()
        visible_ids = {
            cell.tile_id
            for player in state.players
            for cell in player.board.grid.values()
            if cell.tile_id > 0
        }
        visible_ids.update(slot.tile.tile_id for slot in state.draft_slots)
        visible_ids.update(tile.tile_id for _, tile in state.placement_queue)
        visible_ids.update(tile.tile_id for tile in state._drawn_tiles)
        visible_ids.update(tile_id for p in state.players for tile_id in p.board.discarded_tiles)

        hidden_pool = [tile for tile in make_all_tiles() if tile.tile_id not in visible_ids]
        rng.shuffle(hidden_pool)
        world.tile_stack = hidden_pool[: len(state.tile_stack)]
        return world

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def observation(self, state: KingdominoState, player_id: int) -> dict:
        """Public observation with the future tile stack hidden.

        The tile_stack (future draws) is hidden, but all currently
        visible information (boards, draft, scores) is public.
        """
        scores = state.get_scores()
        obs: dict = {
            "current_player": state.current_player_id(),
            "phase": state.phase.value,
            "turn": state.turn,
            "tile_stack_size": len(state.tile_stack),
            "scores": {pid: s["total"] for pid, s in scores.items()},
            "boards": {},
            "draft_slots": [],
            "placement_queue": [(pid, tile.tile_id) for pid, tile in state.placement_queue],
            "placement_idx": state.placement_idx,
            "pick_idx": state.pick_idx,
            "pick_order": list(state.pick_order),
            "drawn_tiles": [tile.tile_id for tile in state._drawn_tiles],
            "discarded_tiles": {p.player_id: list(p.board.discarded_tiles) for p in state.players},
        }

        for p in state.players:
            obs["boards"][p.player_id] = dict(p.board.grid)

        for slot in state.draft_slots:
            obs["draft_slots"].append(
                {
                    "tile_id": slot.tile.tile_id,
                    "selected_by": slot.selected_by,
                }
            )

        return obs

    def observation_string(self, state: KingdominoState, player_id: int) -> str:
        return self.render_state(state)

    def observation_tensor(self, state: KingdominoState, player_id: int) -> list[float]:
        """Numeric observation for neural network input.

        Layout:
            Per player (num_players blocks):
                (2 * board_size - 1)Â² cells Ã— 8 features each (7 terrain one-hot + crown/3)
            Draft (4 slots):
                left_half: 7 terrain + crown/3 = 8
                right_half: 8
                selected_by one-hot: num_players + 1 (available)  = np+1
                â†’ 8+8+(np+1) = 17+np per slot
            Misc:
                current-row tile/king encodings, pick/placement indexes, phase one-hot (4)
                scores (num_players, normalized by 150)
                tile_stack_size / 48
                current player one-hot (num_players)
        """
        np_ = self._num_players
        bs = self._board_size
        half = bs - 1
        t: list[float] = []

        for p_idx in range(np_):
            pid = (player_id + p_idx) % np_
            board = state.players[pid].board
            for y in range(-half, half + 1):
                for x in range(-half, half + 1):
                    placed = board.grid.get((x, y))
                    if placed is not None:
                        terrain_oh = [0.0] * _NUM_TERRAINS
                        terrain_oh[placed.half.terrain] = 1.0
                        t.extend(terrain_oh)
                        t.append(placed.half.crowns / 3.0)
                    else:
                        t.extend([0.0] * _NUM_TERRAINS)
                        t.append(0.0)

        for slot_idx in range(4):
            if slot_idx < len(state.draft_slots):
                slot = state.draft_slots[slot_idx]
                tile = slot.tile
                for half_data in (tile.left, tile.right):
                    terrain_oh = [0.0] * _NUM_TERRAINS
                    terrain_oh[half_data.terrain] = 1.0
                    t.extend(terrain_oh)
                    t.append(half_data.crowns / 3.0)
                sel_oh = [0.0] * (np_ + 1)
                if slot.selected_by is None:
                    sel_oh[np_] = 1.0
                else:
                    sel_oh[(slot.selected_by - player_id) % np_] = 1.0
                t.extend(sel_oh)
            else:
                t.extend([0.0] * (8 + 8 + np_ + 1))

        # Current row and king identity remain visible while selecting the next row.
        for index in range(4):
            if index < len(state.placement_queue):
                pid, tile = state.placement_queue[index]
                for tile_half in (tile.left, tile.right):
                    t.extend(
                        float(tile_half.terrain == terrain) for terrain in range(_NUM_TERRAINS)
                    )
                    t.append(tile_half.crowns / 3.0)
                t.extend(float(pid == (player_id + p) % np_) for p in range(np_))
            else:
                t.extend([0.0] * (16 + np_))
        t.extend(float(state.placement_idx == i) for i in range(5))
        t.extend(float(state.pick_idx == i) for i in range(5))
        t.extend(float(state.phase == phase) for phase in Phase)
        for index in range(4):
            tile_id = state._drawn_tiles[index].tile_id if index < len(state._drawn_tiles) else 0
            t.append(tile_id / 48.0)

        scores = state.get_scores()
        for p_idx in range(np_):
            pid = (player_id + p_idx) % np_
            t.append(scores[pid]["total"] / 150.0)

        t.append(len(state.tile_stack) / 48.0)

        cp_oh = [0.0] * np_
        cp_id = state.current_player_id()
        cp_oh[(cp_id - player_id) % np_] = 1.0
        t.extend(cp_oh)

        for pick in range(4):
            t.extend(
                float(
                    pick < len(state.pick_order)
                    and state.pick_order[pick] == (player_id + seat) % np_
                )
                for seat in range(np_)
            )
        return t

    # ------------------------------------------------------------------
    # Action encoding
    # ------------------------------------------------------------------

    @property
    def num_distinct_actions(self) -> int:
        return _NUM_ACTIONS

    def action_to_int(self, state: KingdominoState, action: Move) -> int:
        if action[0] == "SELECT":
            return int(action[1])
        elif action[0] == "PLACE":
            _, x, y, r = action
            return int(
                _NUM_SELECT
                + (x + _COORD_OFFSET) * _COORD_RANGE * _NUM_ROTATIONS
                + (y + _COORD_OFFSET) * _NUM_ROTATIONS
                + r
            )
        else:
            return _NUM_ACTIONS - 1

    def int_to_action(self, state: KingdominoState, action_int: int) -> Move | None:
        if action_int < _NUM_SELECT:
            return ("SELECT", action_int)
        elif action_int < _NUM_ACTIONS - 1:
            idx = action_int - _NUM_SELECT
            r = idx % _NUM_ROTATIONS
            idx //= _NUM_ROTATIONS
            y = idx % _COORD_RANGE - _COORD_OFFSET
            x = idx // _COORD_RANGE - _COORD_OFFSET
            return ("PLACE", x, y, r)
        elif action_int == _NUM_ACTIONS - 1:
            return ("DISCARD",)
        return None

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def render_state(self, state: KingdominoState) -> str:
        lines = []
        lines.append(f"Turn {state.turn} | Phase: {state.phase.value}")
        pid = state.current_player_id()
        lines.append(f"Current player: P{pid} ({state.players[pid].name})")
        lines.append(f"Tiles remaining: {len(state.tile_stack)}")

        if state.phase == Phase.DRAFT:
            lines.append(f"Pick order: {state.pick_order}")
            lines.append("\nDraft:")
            for i, slot in enumerate(state.draft_slots):
                tag = f" [P{slot.selected_by}]" if slot.selected_by is not None else " [available]"
                lines.append(f"  [{i}] {slot.tile}{tag}")

        if state.phase == Phase.PLACEMENT:
            _, tile = state.placement_queue[state.placement_idx]
            lines.append(f"\nTile to place: {tile}")

        lines.append("")
        for p in state.players:
            score_data = state.get_scores()[p.player_id]
            lines.append(f"--- P{p.player_id} ({p.name}) Score: {score_data['total']} ---")
            lines.append(p.board.render())
            lines.append("")

        return "\n".join(lines)

    def render_action(self, action: Move) -> str:
        if action[0] == "SELECT":
            return f"Select draft slot {action[1]}"
        elif action[0] == "PLACE":
            _, x, y, r = action
            return f"Place at ({x},{y}) rotation {r}"
        elif action[0] == "DISCARD":
            return "Discard tile"
        return str(action)

    def serialize_state(self, state: KingdominoState) -> str:
        return self.render_state(state)

    def parse_action(self, state: KingdominoState, text: str) -> Move | None:
        text = text.strip().upper()
        parts = text.split()
        try:
            if parts[0] == "SELECT":
                return ("SELECT", int(parts[1]))
            if parts[0] == "PLACE":
                return ("PLACE", int(parts[1]), int(parts[2]), int(parts[3]))
            if parts[0] == "DISCARD":
                return ("DISCARD",)
        except (ValueError, IndexError):
            pass
        return None
