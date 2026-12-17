from __future__ import annotations

import pytest


def test_local_diagnostic_checkpoint_replays_fixed_work(tmp_path):
    import json

    from experiments.solitaire_diagnostics import diagnose_solitaire, replay_decision

    summary = diagnose_solitaire(
        output_dir=tmp_path, seed=1810, pimc_worlds=2, max_decisions=3, capture_turn=2
    )
    assert summary["status"] == "decision_cutoff"
    assert summary["reward"] is None
    events = [json.loads(line) for line in (tmp_path / "decisions.jsonl").read_text().splitlines()]
    replay = replay_decision(tmp_path / "checkpoint.json")
    expected = next(
        row["action"] for row in events if row["event"] == "finish" and row["turn"] == 2
    )
    assert replay["action"] == expected
    assert replay["state_restored"] and replay["sampled_worlds_match"]
    assert summary["inner_search_count"] > 0
    assert summary["timeout_count"] == 0


def test_canceled_diagnostic_retains_predecision_evidence(monkeypatch, tmp_path):
    import json

    from agents.tree_search_agent import AlphaBetaAgent
    from experiments.solitaire_diagnostics import diagnose_solitaire

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(AlphaBetaAgent, "select_action", interrupt)
    summary = diagnose_solitaire(output_dir=tmp_path, seed=1810, capture_turn=0)
    assert summary["status"] == "interrupted"
    assert summary["reward"] is None
    assert summary["decision_count"] == 0
    assert json.loads((tmp_path / "checkpoint.json").read_text())["turn"] == 0
    events = [json.loads(line) for line in (tmp_path / "decisions.jsonl").read_text().splitlines()]
    assert events[-2]["event"] == "start"
    assert events[-1]["event"] == "unfinished"
    assert summary["unfinished_decision_count"] == 1
    with pytest.raises(FileExistsError):
        diagnose_solitaire(output_dir=tmp_path, seed=1810)


def test_diagnostic_distinguishes_one_slow_call_from_many_calls():
    from experiments.solitaire_diagnostics import summarize_decisions

    def event(sec):
        return {"event": "finish", "elapsed_sec": sec, "inner_searches": []}

    one = summarize_decisions([event(10), event(0.01)], 10.1)
    many = summarize_decisions([event(0.1) for _ in range(100)], 10.1)
    assert one["slowest_decision_fraction"] > 0.99
    assert many["slowest_decision_fraction"] == pytest.approx(0.01)
    assert one["max_ms"] == 10000 and many["max_ms"] == 100
    assert one["overhead_sec"] == pytest.approx(0.09)


@pytest.mark.parametrize("durations", [[5.0, 0.01, 0.01], [0.1, 0.1, 0.1]])
def test_diagnostic_timing_measures_injected_calls(monkeypatch, tmp_path, durations):
    import experiments.solitaire_diagnostics as diag
    from agents.tree_search_agent import AlphaBetaAgent

    now = [0.0]
    remaining = iter(durations)
    monkeypatch.setattr(diag.time, "perf_counter", lambda: now[0])

    def select(agent, game, state):
        now[0] += next(remaining)
        return game.legal_actions(state)[0]

    monkeypatch.setattr(AlphaBetaAgent, "select_action", select)
    result = diag.diagnose_solitaire(output_dir=tmp_path, seed=1810, max_decisions=3)
    assert result["decision_total_sec"] == pytest.approx(sum(durations))
    assert result["max_ms"] == pytest.approx(max(durations) * 1000)
    assert result["overhead_sec"] == 0
