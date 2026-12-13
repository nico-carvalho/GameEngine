"""Regressions for cleanup findings that changed observable behavior."""

from __future__ import annotations

import sys

import pytest

from agents.llm_agent import LLMAgent
from agents.random_agent import RandomAgent
from cli import benchmark_agents
from engine.seeds import call_seeded_factory
from experiments.benchmark import Benchmark
from games.four_in_a_row.game import FourInARowGame
from llm.state_serialization import serialize_for_llm
from rl.learn.common.replay import ReplayBuffer as UniformReplayBuffer
from rl.replay_buffer import ReplayBuffer, Transition


@pytest.mark.parametrize("players", [2, 3, 4])
def test_benchmark_duplicate_seats_and_omitted_seed(monkeypatch, capsys, players):
    captured = []

    class CaptureBenchmark(Benchmark):
        def run(self):
            captured.append(self)
            return {}

    monkeypatch.setattr(benchmark_agents, "Benchmark", CaptureBenchmark)
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark", "--game", "kingdomino", "--agents", *(["random"] * players), "--games", "1"],
    )
    benchmark_agents.main()
    bench = captured[0]
    assert list(bench.agents) == [f"Random #{seat + 1}" for seat in range(players)]
    assert isinstance(bench.seed, int)
    assert bench.metadata["seed"] == bench.seed
    assert f"Master seed: {bench.seed}" in capsys.readouterr().out
    for seat, (actual, expected) in enumerate(
        zip(bench._agents_for(list(bench.agents), bench.seed), bench.agents.values(), strict=True)
    ):
        assert actual.label == expected.label
        assert actual._rng.getstate() == RandomAgent(seed=bench.seed + seat)._rng.getstate()


def test_seeded_benchmark_reproduces_complete_action_trace(monkeypatch):
    import experiments.benchmark as module

    run_match = module.run_match
    traces = []

    def capture(*args, **kwargs):
        result = run_match(*args, **kwargs)
        traces.append((result.rewards, [(move.player_id, move.action) for move in result.moves]))
        return result

    monkeypatch.setattr(module, "run_match", capture)
    for _ in range(2):
        bench = Benchmark(
            FourInARowGame(),
            {"a": RandomAgent(), "b": RandomAgent()},
            num_games=3,
            verbose=False,
            seed=71,
            agent_factories={
                "a": lambda seed=None: RandomAgent(seed=seed),
                "b": lambda seed=None: RandomAgent(seed=seed),
            },
        )
        bench.run()
    assert traces[:3] == traces[3:]


def test_factory_compatibility_does_not_hide_constructor_typeerror():
    assert call_seeded_factory(lambda: "legacy", 4) == "legacy"
    assert call_seeded_factory(lambda name="old": name, 4) == "old"
    assert call_seeded_factory(lambda value: value, 4) == 4
    assert call_seeded_factory(lambda *, seed: seed, 4) == 4
    calls = []

    def broken(seed=None):
        calls.append(seed)
        raise TypeError("constructor failed")

    with pytest.raises(TypeError, match="constructor failed"):
        call_seeded_factory(broken, 4)
    assert calls == [4]


@pytest.mark.parametrize(
    "response",
    ["Player 0: [2]", "I considered 3 moves; choose [1].", "[2] or [3]", "[2", "2]", "-1", "7"],
)
def test_llm_rejects_ambiguous_or_invalid_numbers(response):
    assert LLMAgent(llm_fn=lambda _: response)._parse_response(response, list(range(7))) is None


@pytest.mark.parametrize("response", ["2", "[2]", "  [2]\n"])
def test_llm_accepts_complete_action_number(response):
    assert LLMAgent(llm_fn=lambda _: response)._parse_response(response, list(range(7))) == 2


def test_llm_retries_invalid_response_and_uses_seeded_fallback():
    replies = iter(["Player 0: [2]", "[2]"])
    game = FourInARowGame()
    state = game.initial_state()
    assert LLMAgent(llm_fn=lambda _: next(replies)).select_action(game, state) == 2
    first = LLMAgent(llm_fn=lambda _: "ambiguous", max_retries=1, seed=31)
    second = LLMAgent(llm_fn=lambda _: "ambiguous", max_retries=1, seed=31)
    assert [first.select_action(game, state) for _ in range(20)] == [
        second.select_action(game, state) for _ in range(20)
    ]


def test_legacy_replay_uses_shared_sampling_order_and_readiness():
    legacy = ReplayBuffer(capacity=3, seed=9, ready_size=2)
    shared = UniformReplayBuffer(capacity=3, seed=9)
    for index in range(5):
        item = Transition(index, index, 0.0, index + 1, False, 0)
        legacy.push(item)
        shared.push(item)
    assert legacy.is_ready
    assert list(legacy) == list(shared)
    assert legacy.sample(2) == shared.sample(2)
    assert legacy.sample(100) == shared.sample(100)
    legacy.clear()
    assert not legacy.is_ready
    with pytest.raises(ValueError, match="capacity"):
        ReplayBuffer(capacity=0)
    with pytest.raises(ValueError, match="batch_size"):
        legacy.sample(0)


def test_llm_serializer_uses_observation_not_full_hidden_state():
    from games.schotten_totten.game import SchottenTottenGame

    game = SchottenTottenGame(seed=17)
    state = game.initial_state()
    assert serialize_for_llm(game, state) == game.observation_string(
        state, game.current_player(state)
    )
    assert serialize_for_llm(game, state, 1) == game.observation_string(state, 1)


def test_linear_q_package_imports_and_trains_with_shared_feature_schema():
    from rl.learn.common.encoding import FEATURE_NAMES
    from rl.learn.linear import LinearQConfig, train_linear_q

    first = train_linear_q(LinearQConfig(rows=4, cols=4, episodes=3, seed=8))
    second = train_linear_q(LinearQConfig(rows=4, cols=4, episodes=3, seed=8))
    assert tuple(first.weights) == FEATURE_NAMES
    assert first.weights == second.weights
    assert any(value != 0 for value in first.weights.values())


def test_search_teacher_constructor_error_is_not_retried():
    from rl.search_data import _build_agent

    calls = []

    def broken(player_id=0):
        calls.append(player_id)
        raise TypeError("teacher constructor failed")

    with pytest.raises(TypeError, match="teacher constructor failed"):
        _build_agent(broken, 1)
    assert calls == [1]


def test_self_play_repeats_chance_and_agent_traces_with_seed():
    from games.schotten_totten.game import SchottenTottenGame
    from rl.self_play import SelfPlayRunner

    def collect():
        buffer = ReplayBuffer(seed=12)
        game = SchottenTottenGame(seed=12)
        runner = SelfPlayRunner(
            game,
            lambda: RandomAgent(seed=13),
            buffer,
            games_per_iteration=2,
            seed=14,
        )
        runner.run_iteration()
        return [
            (
                game.serialize_state(item.state),
                item.action,
                item.reward,
                game.serialize_state(item.next_state),
                item.done,
            )
            for item in buffer
        ]

    first = collect()
    assert first
    assert first == collect()


def test_cli_result_prints_with_windows_redirected_output_encoding(monkeypatch):
    import io

    from engine.environment import MatchResult
    from visualization.cli_renderer import CLIRenderer

    output = io.BytesIO()
    console = io.TextIOWrapper(output, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    CLIRenderer(FourInARowGame()).render_result(
        MatchResult(
            game_name="4 in a Row",
            num_turns=7,
            rewards={0: 1.0, 1: 0.0},
            agent_labels={0: "Random"},
        )
    )
    console.flush()
    assert b"[top reward]" in output.getvalue()
    assert b"Winner: P0" in output.getvalue()


@pytest.mark.parametrize("checkpoint_name", ["model-base", "checkpoint.pt"])
def test_rl_checkpoint_scoring_uses_dedicated_factories(monkeypatch, tmp_path, checkpoint_name):
    from agents.model_catalog import MODEL_CATALOG
    from rl import four_in_a_row_score as scoring
    from rl.four_in_a_row_eval import RLEvalReport

    loaded = []
    checkpoint = tmp_path / checkpoint_name

    def snapshot(checkpoint_path):
        from rl.four_in_a_row_cnn import InferenceSnapshot

        loaded.append(checkpoint_path)
        return InferenceSnapshot({}, None, "test")

    monkeypatch.setattr(scoring, "load_snapshot", snapshot)

    def load_policy(*, _snapshot):
        assert _snapshot.sha256 == "test"
        return lambda game, state: game.legal_actions(state)[0]

    monkeypatch.setattr(scoring, "load_four_in_a_row_state_policy_fn", load_policy)
    monkeypatch.setattr(
        scoring,
        "evaluate_four_in_a_row_checkpoint",
        lambda **_: RLEvalReport(str(checkpoint), 0.0, 0, 4),
    )
    result = scoring.score_four_in_a_row_checkpoint(
        checkpoint_dir=str(checkpoint),
        dataset_path=None,
        opening_limit=1,
        games_per_pair=1,
        profile="tiny",
        seed=9,
    )
    expected_path = (
        checkpoint if checkpoint.suffix == ".pt" else checkpoint / "four_in_a_row/latest.pt"
    )
    assert loaded == [expected_path]
    assert result["scorecard"]["total_games"] == 8
    assert result["scorecard"]["clean_game_rate"] == 1.0
    assert {row["opponent"] for row in result["pairs"]} == {
        "heuristic",
        "heuristic_tuned",
        "mcts_trunc_8_fast",
        "alphabeta",
    }
    assert result["scorecard"]["metadata"]["integrity"]["candidate_role"] == "pure_rl_checkpoint"
    assert not result["promotion_passed"]
    assert "rl" not in MODEL_CATALOG


def test_checkpoint_score_cli_prints_gates_without_numeric_fields(monkeypatch, capsys):
    from cli import score_rl_checkpoint

    result = {
        "promotion_passed": False,
        "score": 0.0,
        "hard_gate_score": 0.0,
        "components": {
            "tactical_accuracy": 0.0,
            "tactical_holdout_accuracy": None,
            "policy_top1": None,
            "policy_top3": None,
            "value_mae": None,
            "avg_play_reward": 0.0,
            "avg_decision_ms": 0.1,
            "p95_decision_ms": 0.2,
        },
        "gates": [{"name": "independent_training_lineage", "passed": False}],
    }
    monkeypatch.setattr(score_rl_checkpoint, "score_four_in_a_row_checkpoint", lambda **_: result)
    monkeypatch.setattr(sys, "argv", ["score", "--checkpoint-dir", "model"])
    score_rl_checkpoint.main()
    assert "FAIL independent_training_lineage: n/a >= n/a" in capsys.readouterr().out


def test_wilson_interval_respects_other_confidence_levels():
    from experiments.evaluation_metrics import win_rate_confidence_interval

    low, high = win_rate_confidence_interval(5, 10, confidence=0.90)
    assert (low, high) == pytest.approx((0.2692718211382672, 0.7307281788617328))
    assert high - low < (
        win_rate_confidence_interval(5, 10, confidence=0.95)[1]
        - win_rate_confidence_interval(5, 10, confidence=0.95)[0]
    )
    with pytest.raises(ValueError, match="confidence"):
        win_rate_confidence_interval(5, 10, confidence=1.0)
    with pytest.raises(ValueError, match="wins"):
        win_rate_confidence_interval(11, 10)
