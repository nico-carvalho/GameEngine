"""Freeze the plan and match IDs of the pre-split reference campaign."""

import subprocess
import sys

import pytest

from strategy.planning import CampaignPlan
from strategy.types import StrategyExperimentSpec


def test_pre_split_campaign_plan():
    plan = CampaignPlan(
        StrategyExperimentSpec(
            "four_in_a_row",
            (2,),
            ("random", "heuristic"),
            games_per_configuration=6,
            seed=19,
            metadata={"intervention_blocks": 2},
            comparison_profiles=("interactive",),
        ),
        "contract",
    )
    assert plan.seed_plan() == [
        (19, False, True),
        (20, True, True),
        (21, True, False),
        (22, True, False),
        (23, False, False),
        (24, False, False),
    ]
    first = plan.model_lineups(2)[0][1]
    assert plan.match_id(2, first, "tournament", 19, False, None) == "b40409fffee309a3"
    assert plan.match_id(2, first, "tournament", 20, False, None) == "45ff33896b4e4d76"
    report = plan.execution_plan()
    assert report["estimated_total_matches"] == 560
    counts = report["player_counts"][0]
    assert counts["lineups"] == 4
    assert counts["observational_matches"] == 48
    assert counts["intervention_matches"] == 512
    assert counts["treatments"] == 32
    assert counts["minimum_treatment_blocks_by_model"] == {"random": 8, "heuristic": 8}


@pytest.mark.multiprocess
def test_analysis_and_validation_do_not_import_the_runner():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules['strategy.runner'] = None
from strategy.analysis import analyze_store, persist_analysis
from strategy.queries import validate_collection
from strategy.service import StrategyCatalog
from strategy.provenance import provenance
from strategy.recovery import recover_publication
""",
        ],
        check=True,
    )
