from agents.mcts_agent import MCTSAgent
from algorithms.mcts.search import MCTSSearch
from games.four_in_a_row.game import FourInARowGame


def _play(state, moves):
    for col in moves:
        state.apply_move(col)


def test_last_open_column_skips_search_without_a_tactical_win_or_block():
    game = FourInARowGame(rows=4, cols=4)
    state = game.initial_state()
    _play(state, [0, 1, 0, 1, 1, 0, 1, 0, 2, 2, 2, 2])

    assert game.legal_actions(state) == [3]
    assert game.mcts_rollout_extension(state, base_depth=1) == 4
    before = game.state_key(state)
    result = MCTSSearch(iterations=10, seed=19).search_result(game, state)
    assert result.chosen_action == 3
    assert result.metadata["selector_mode"] == "single_legal_action"
    assert result.metadata["forced_action"] is False
    assert result.simulation_count == 0
    assert game.state_key(state) == before


def test_mcts_takes_forced_immediate_win():
    game = FourInARowGame()
    state = game.initial_state()
    _play(state, [0, 6, 1, 6, 2, 5])

    agent = MCTSAgent(iterations=50, seed=1)

    assert agent.select_action(game, state) == 3
    stats = agent.last_search_stats()
    assert stats is not None
    assert stats.iterations == 0
    assert stats.extra["forced_action"] is True
    assert stats.extra["selector_mode"] == "forced_action"
    assert stats.extra["single_legal_action"] is False
    assert stats.extra["chance_outcome_mode"] == "exact"
    assert "leaf_value_source" in stats.extra


def test_mcts_blocks_single_forced_immediate_loss():
    game = FourInARowGame()
    state = game.initial_state()
    _play(state, [6, 0, 6, 1, 5, 2])

    agent = MCTSAgent(iterations=50, seed=1)

    assert agent.select_action(game, state) == 3
    stats = agent.last_search_stats()
    assert stats is not None
    assert stats.iterations == 0
    assert stats.extra["forced_action"] is True
    assert stats.extra["selector_mode"] == "forced_action"


def test_mcts_searches_when_no_forced_action_exists():
    game = FourInARowGame()
    state = game.initial_state()

    agent = MCTSAgent(iterations=3, seed=1)
    action = agent.select_action(game, state)

    assert action in game.legal_actions(state)
    stats = agent.last_search_stats()
    assert stats is not None
    assert stats.iterations == 3
    assert stats.extra["forced_action"] is False
    assert stats.extra["selector_mode"] == "mcts"
    assert stats.extra["single_legal_action"] is False
    assert stats.extra["tree_reuse"] is False
    assert stats.extra["chance_outcome_mode"] == "exact"
    assert "leaf_value_source" in stats.extra
