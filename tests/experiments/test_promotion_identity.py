import pickle

import pytest

from engine.config_registry import ConfigRegistry
from engine.parallel import AgentFactory
from experiments import heuristic_promotion as hp
from games.four_in_a_row.evaluation import DEFAULT_WEIGHTS
from games.registry import make_game


def test_changed_candidate_refused(tmp_path):
    reg = ConfigRegistry(str(tmp_path))
    candidate = reg.save("four_in_a_row", "heuristic", dict(DEFAULT_WEIGHTS))
    candidate.params["piece_center"] = 100
    with pytest.raises(ValueError, match="candidate"):
        hp.promote_heuristic_config_if_better(
            game_key="four_in_a_row", candidate=candidate, config_dir=str(tmp_path), max_turns=0
        )
    assert not list(tmp_path.rglob("best_model.json"))


def test_registry_compare_and_publish(tmp_path):
    reg = ConfigRegistry(str(tmp_path))
    a = reg.save("odin", "heuristic", {"param": 1})
    b = reg.save("odin", "heuristic", {"param": 2})
    reg.mark_best("odin", "heuristic", version=a.version, expected=(a, None))
    with pytest.raises(ValueError, match="changed"):
        reg.mark_best("odin", "heuristic", version=b.version, expected=(b, None))
    assert reg.load_best("odin", "heuristic").params == a.params
    reg.mark_best("odin", "heuristic", version=b.version, expected=(b, a))
    assert reg.load_best("odin", "heuristic").params == b.params


def test_worker_resolves_promoted_weights(tmp_path):
    reg = ConfigRegistry(str(tmp_path))
    entry = reg.save("four_in_a_row", "heuristic", dict(DEFAULT_WEIGHTS))
    reg.mark_best("four_in_a_row", "heuristic", version=entry.version)
    game = make_game("four_in_a_row")
    worker = pickle.loads(pickle.dumps(AgentFactory("heuristic", config_dir=str(tmp_path))))
    agent = worker(game=game)
    assert agent._evaluator._heuristic_weights == entry.params
    assert agent.select_action(game, game.initial_state()) == hp.make_heuristic(
        game, weights=entry.params
    ).select_action(game, game.initial_state())


def test_promotion_requires_distinct_complete_rotations():
    rows = [
        dict(
            seed=i,
            candidate_seat=seat,
            score_eligible=True,
            candidate_reward=float(i > 0),
            opening_moves=[i, 3],
        )
        for i in range(4)
        for seat in range(2)
    ]

    def eligible():
        return hp._comparison_blocks("four_in_a_row", rows, 2)

    assert len(eligible()) == 4
    rows[-1]["opening_moves"] = [0, 3]
    assert not eligible()
    rows[-1]["opening_moves"] = [3, 3]
    rows[-1]["score_eligible"] = False
    assert not eligible()
    rows.pop()
    assert not eligible()


@pytest.mark.parametrize("seed,stride", [(0, 0), (0, 4), (43, 7)])
def test_reservations_cover_real_deals_and_custom_strides(seed, stride):
    from engine.seeds import derive_seed

    meta = dict(
        fitness_seed=seed,
        generations=4,
        seed_batch_stride=stride,
        games_per_eval=4,
        validation_games=8,
        validation_seed=seed,
    )
    final = hp.reserved_deals("solitaire", "promotion", seed)
    assert len(final) == 64
    hp.check_tuning_schedule(meta, final)
    for overlap in (seed * 10000 + stride * 3 + 2, derive_seed(seed, "validation:v2:0")):
        with pytest.raises(ValueError, match="overlap"):
            hp.check_tuning_schedule(meta, final | {overlap})
    openings = hp.build_scoring_cases(
        "four_in_a_row", hp.promotion_suite("four_in_a_row", "promotion")
    )
    assert len(openings) == 8
    assert all(tuple(case.opening_moves) not in {(), (3, 3)} for case in openings)


@pytest.mark.parametrize("lineage", [{}, {"schedule": "tuning-v2"}])
def test_untraceable_candidate_cannot_publish(tmp_path, monkeypatch, lineage):
    reg = ConfigRegistry(str(tmp_path))
    candidate = reg.save("odin", "heuristic", {"x": 1}, metadata=lineage)

    def score(**kwargs):
        games = [
            dict(
                seed=i,
                candidate_seat=seat,
                opening_moves=[],
                candidate_reward=float(i != 0),
                score_eligible=True,
            )
            for i in range(64)
            for seat in (0, 1)
        ]
        return dict(
            passed=True,
            metadata=dict(integrity=dict(promotion_eligible=True), cases=64),
            opponents=[dict(games=games)],
        )

    monkeypatch.setattr(hp, "_score_candidate_vs_best", score)
    result = hp.promote_heuristic_config_if_better(
        game_key="odin", candidate=candidate, config_dir=str(tmp_path)
    )
    assert not result.promoted and "schedule" in result.reason
    assert not result.candidate_scorecard["metadata"]["integrity"]["promotion_eligible"]
    assert not list(tmp_path.rglob("best_model.json"))


def test_small_deal_screen_is_inconclusive():
    import itertools

    for gains in itertools.product((-0.5, 0, 0.5), repeat=4):
        assert hp._gain_evidence(list(gains), solo=False)["gain_95_ci"] == [None, None]
    assert hp._gain_evidence([0.5] * 7 + [0] * 57, solo=False)["gain_95_ci"] == [None, None]
    assert hp._gain_evidence([0.5] * 40 + [0] * 24, solo=False)["gain_95_ci"][0] > 0
    assert hp._gain_evidence([0.5] * 32 + [-0.5] * 32, solo=False)["gain_95_ci"][0] < 0


def test_verified_promotion_uses_exact_predeclared_deals(tmp_path, monkeypatch):
    reg = ConfigRegistry(str(tmp_path))
    candidate = reg.save(
        "odin",
        "heuristic",
        {"x": 1},
        metadata=dict(
            schedule="tuning-v2",
            fitness_seed=3,
            validation_games=8,
            validation_seed=6,
            seed_batch_stride=4,
            generations=2,
            games_per_eval=4,
        ),
    )
    deals = hp.reserved_deals("odin", "promotion", 3)

    def score(**kwargs):
        games = [
            dict(
                seed=i,
                candidate_seat=seat,
                opening_moves=[],
                candidate_reward=float(j > 0),
                score_eligible=True,
            )
            for j, i in enumerate(sorted(deals))
            for seat in (0, 1)
        ]
        return dict(
            passed=True,
            metadata=dict(integrity=dict(promotion_eligible=True), cases=64),
            opponents=[dict(games=games)],
        )

    monkeypatch.setattr(hp, "_score_candidate_vs_best", score)

    def run(seed):
        return hp.promote_heuristic_config_if_better(
            game_key="odin", candidate=candidate, config_dir=str(tmp_path), seed=seed
        )

    assert not run(4).promoted
    deals.add(0)
    with pytest.raises(ValueError, match="reserved"):
        run(3)
    deals.remove(0)
    assert run(3).promoted
    assert reg.load_best("odin", "heuristic").params == candidate.params
