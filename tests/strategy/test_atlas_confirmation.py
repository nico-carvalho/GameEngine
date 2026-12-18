import pytest

from strategy.analysis import _claims
from strategy.statistics import cluster_sign_flip_p
from strategy.types import StrategyExperimentSpec, artifact_versions


@pytest.mark.parametrize(
    "models, primary, expected",
    [
        (("random",), "random", -0.5),
        (("random", "heuristic"), "heuristic", 0.5),
    ],
)
def test_initiative_interval_uses_the_reported_models(models, primary, expected):
    spec = StrategyExperimentSpec("four_in_a_row", (2,), models, interventions=False)
    rows = [
        {
            "player_count": 2,
            "seed": seed,
            "instruments": {0: f"{model}@{spec.profile}"},
            "rewards": {0: 0.5, 1: 0.5}
            if seed == 1
            else {0: float(model != "random"), 1: float(model == "random")},
            "holdout": False,
            "intervention": False,
            "clean": True,
        }
        for model in models
        for seed in (1, 2)
    ]
    claim = _claims({"spec": spec.to_dict()}, rows, [], {}, {"score": 0})[0]
    assert claim.model_effects == {f"{primary}@{spec.profile}": expected}
    assert claim.sample_size == 2
    assert claim.effect == expected
    assert (claim.ci_low, claim.ci_high) == (expected - 0.5, expected + 0.5)


@pytest.mark.slow
def test_reversal_hidden_by_random_control():
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("heuristic", "alphabeta", "random"),
        comparison_profiles=("interactive",),
        interventions=False,
    )
    run = dict(
        spec=spec.to_dict(),
        confirmation_finalizing=True,
        provenance={"artifact_versions": artifact_versions(spec.game_key)},
    )
    rows = []
    for h in (False, True):
        for m in spec.model_keys:
            for p in (spec.profile, *spec.comparison_profiles):
                for j in range(100):
                    win = j < (90 if h or m == "random" else 45)
                    rows.append(
                        dict(
                            player_count=2,
                            seed=j + 100 * h,
                            instruments={0: m + "@" + p, 1: m + "@" + p},
                            rewards={0: float(win), 1: float(not win)},
                            holdout=h,
                            intervention=False,
                            clean=True,
                        )
                    )
    for sign in (1, -1):
        claim = _claims(run, rows, [], {}, dict(score=0))[0]
        assert claim.status.value != "robust"
        assert sign * claim.effect < 0
        for row in rows:
            row["rewards"] = {p: 1 - v for p, v in row["rewards"].items()}


def test_full_family_resolution_and_null():
    assert cluster_sign_flip_p({"a": {str(i): [1 + i % 2] for i in range(40)}}) < 0.05 / (40 * 6)
    assert cluster_sign_flip_p({"a": {str(i): [(-1) ** i] for i in range(40)}}) == 1


def test_confirmation_rejects_infeasible_plan():
    import pytest

    from strategy.runner import _provenance

    with pytest.raises(ValueError, match="confirmation"):
        _provenance(
            StrategyExperimentSpec(
                "four_in_a_row",
                (2,),
                ("heuristic", "alphabeta"),
                games_per_configuration=2,
                metadata={"sampling_plan": "confirmatory"},
            )
        )


def test_profile_caps_are_resolved_by_the_factories():
    from strategy.runner import _provenance

    spec = StrategyExperimentSpec(
        "odin",
        (2,),
        ("heuristic", "is_puct_fast"),
        comparison_profiles=("interactive",),
        interventions=False,
    )
    assert not _provenance(spec)["evidence_policy"]["distinct_budgets"]


def test_effective_fast_budgets_and_aliases():
    from strategy.provenance import provenance

    spec = StrategyExperimentSpec(
        "odin",
        (2,),
        ("heuristic", "mcts_trunc_8_fast", "is_puct_fast"),
        comparison_profiles=("interactive", "legacy_batch"),
        determinization_worlds=3,
        interventions=False,
    )
    policy = provenance(spec)["evidence_policy"]
    assert policy["profile_aliases"] == {"interactive": "tournament"}
    assert policy["distinct_budgets"]
    assert len(policy["required_instruments"]) == 6
    assert all("@interactive" not in name for name in policy["required_instruments"])
    budgets = policy["effective_budgets"]
    assert budgets["interactive"] == budgets["tournament"]
    for profile, first_check in (("tournament", 252), ("legacy_batch", 152)):
        mcts = budgets[profile]["mcts_trunc_8_fast"]
        assert mcts["time_limit_sec"] == 0.025 and mcts["adaptive_stopping"]
        assert mcts["first_adaptive_check"] == first_check
        assert mcts["iteration_budget_semantics"] == "deadline_replaces_iteration_cap"
        assert mcts["outer_pimc_worlds"] == 3
        puct = budgets[profile]["is_puct_fast"]
        assert puct["outer_pimc_worlds"] == 0
        assert puct["iteration_budget_semantics"] == "iteration_and_deadline_caps"
        assert puct["time_limit_sec"] == 0.025 and puct["iterations"] == 50


@pytest.mark.slow
def test_confirm_cli_freezes_source_and_uses_fresh_blocks(monkeypatch, capsys, tmp_path):
    import sys

    import pytest

    from cli import analyze_strategy as cli
    from strategy.runner import _provenance

    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("heuristic", "mcts_trunc_8_fast"),
        comparison_profiles=("legacy_batch",),
        games_per_configuration=40,
        interventions=True,
    )
    source = dict(
        run=dict(spec=spec.to_dict(), provenance=_provenance(spec)),
        integrity={"verified": True},
        historical=False,
        claims=[
            dict(
                question_key="opening",
                player_count=2,
                status="exploratory",
                effect=-0.15,
                sensitivity={"treatment": "column:0"},
            )
        ],
    )
    monkeypatch.setattr(cli.StrategyCatalog, "verify_run", lambda *_: {"verified": True})
    monkeypatch.setattr(cli.StrategyCatalog, "get_run", lambda *_: source)
    captured = []

    def plan(runner):
        captured.append((runner.spec, _provenance(runner.spec)))
        return {"run": {}, "summary": {}}

    monkeypatch.setattr(cli.StrategyRunner, "run", plan)
    argv = ["atlas", "confirm", "sample", "--output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    fixed, provenance = captured.pop()
    assert fixed.target_ci_half_width is None and fixed.metadata["directions"] == {"2:column:0": -1}
    assert fixed.seed > max(
        b["seed"] for b in source["run"]["provenance"]["seed_schedule"]["blocks"]
    )
    assert provenance["evidence_policy"]["opening_alpha"] == 0.05 / 16
    argv.extend(["--target-ci", "0.1"])
    cli.main()
    assert captured.pop()[0].metadata["sampling_plan"] == "exploratory"
    assert "Exploratory" in capsys.readouterr().out
    source["run"]["provenance"]["weights_fingerprint"] = "changed"
    with pytest.raises(ValueError, match="weights_fingerprint"):
        cli.main()


@pytest.mark.slow
def test_causal_confirmation_requires_frozen_sign_in_every_instrument():
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("heuristic", "mcts_trunc_8_fast"),
        comparison_profiles=("legacy_batch",),
        stopping_min_games=10,
        metadata={"directions": {"2:a": 1}, "sampling_plan": "confirmatory"},
    )
    planned = {}
    run = dict(
        spec=spec.to_dict(),
        confirmation_finalizing=True,
        provenance=dict(
            artifact_versions=artifact_versions(spec.game_key), planned_treatments=planned
        ),
    )
    matches = []
    decisions = []
    for seed in range(32):
        planned[f"p2:seed{seed}:group:opening"] = ["a", "b"]
        for model in spec.model_keys:
            for profile in (spec.profile, *spec.comparison_profiles):
                instrument = f"{model}@{profile}"
                fields = dict(
                    player_count=2,
                    seed=seed,
                    holdout=seed >= 16,
                    instruments={0: instrument, 1: instrument},
                    clean=True,
                )
                decisions.append(
                    dict(
                        **fields,
                        player_id=0,
                        intervention=False,
                        opening_role="opener",
                        opening_labels=["a" if seed % 2 else "b"],
                        rewards={0: float(seed % 2)},
                    )
                )
                for label in ("a", "b"):
                    value = 0.0 if label == "b" else 0.6 + 0.2 * (seed % 2)
                    matches.append(
                        dict(
                            **fields,
                            intervention=True,
                            treatment_player=0,
                            treatment=label,
                            block_key=f"p2:{instrument}:seed{seed}:group:opening",
                            rewards={0: value, 1: 1 - value},
                        )
                    )

    def claim():
        return next(
            c
            for c in _claims(run, matches, decisions, {}, dict(score=0))
            if c.sensitivity["treatment"] == "a"
        )

    assert claim().status.value == "robust"
    for row in matches:
        if row["holdout"] and row["instruments"][0] == "heuristic@legacy_batch":
            row["rewards"] = {p: 1 - v for p, v in row["rewards"].items()}
    assert claim().status.value != "robust"


@pytest.mark.slow
def test_confirm_preserves_capped_control_group(tmp_path, monkeypatch):
    import sys

    import pytest

    from cli import analyze_strategy as cli
    from strategy.runner import _provenance

    target = "response:column:0>column:0"
    spec = StrategyExperimentSpec(
        "four_in_a_row",
        (2,),
        ("heuristic", "mcts_trunc_8_fast"),
        comparison_profiles=("legacy_batch",),
        games_per_configuration=40,
        metadata={"max_intervention_arms": 9},
    )
    original = _provenance(spec)
    groups = [arms for arms in original["planned_treatments"].values() if target in arms]
    assert groups and all(len(arms) == 2 for arms in groups)
    source = dict(
        run=dict(spec=spec.to_dict(), provenance=original),
        integrity={"verified": True},
        historical=False,
        claims=[
            dict(
                question_key="opening",
                player_count=2,
                status="exploratory",
                effect=0.1,
                sensitivity={"treatment": target},
            )
        ],
    )
    monkeypatch.setattr(cli.StrategyCatalog, "verify_run", lambda *_: {"verified": True})
    monkeypatch.setattr(cli.StrategyCatalog, "get_run", lambda *_: source)

    def plan(runner):
        current = _provenance(runner.spec)
        assert current["planned_treatments"]
        assert all(arms == groups[0] for arms in current["planned_treatments"].values())
        return {"run": {}, "summary": {}}

    monkeypatch.setattr(cli.StrategyRunner, "run", plan)
    monkeypatch.setattr(sys, "argv", ["atlas", "confirm", "sample", "--output-dir", str(tmp_path)])
    cli.main()
    groups[-1].append("extra")
    with pytest.raises(ValueError, match="compar"):
        cli.main()
