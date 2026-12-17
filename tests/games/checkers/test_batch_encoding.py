"""Regression coverage from tests/test_evidence_outcomes.py at 11ff0c4."""

from games.registry import make_game


def test_checkers_batch_ids_are_local_to_each_position():
    from games.checkers.state import P0_KING, P1_MAN, CheckersState

    g = make_game("checkers")
    board = [[0] * 10 for _ in range(10)]
    board[3][0] = P0_KING
    for row, col in [(6, 5), (2, 7), (5, 0), (8, 3), (0, 3), (5, 8), (6, 3)]:
        board[row][col] = P1_MAN
    for s in (g.initial_state(), CheckersState(board=board)):

        def check(state):
            encode = g.action_encoder(state)
            actions = g.legal_actions(state)
            codes = [encode(a) for a in actions]
            assert codes == [g.action_to_int(state, a) for a in actions]
            assert [g.int_to_action(state, c) for c in codes] == actions
            assert sorted(codes) == [i for i, v in enumerate(g.legal_actions_mask(state)) if v]
            return codes

        original = check(s)
        a = g.legal_actions(s)[0]
        undo = g.apply_action(s, a)
        check(s)
        g.undo_action(s, undo)
        assert check(s) == original
