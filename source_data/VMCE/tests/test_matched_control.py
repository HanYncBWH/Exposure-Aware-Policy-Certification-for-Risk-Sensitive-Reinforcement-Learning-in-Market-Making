from __future__ import annotations

import pytest

from ai_rl_continuation.matched_control import scenario_paired_policy_bootstrap


def test_matched_control_averages_model_seeds_inside_scenario() -> None:
    rows = []
    for scenario, base in ((1, 10.0), (2, 20.0)):
        rows.extend(
            [
                {
                    "method": "Ordinary",
                    "evaluation_split": "ID",
                    "scenario_seed": scenario,
                    "canonical_objective": base,
                },
                {
                    "method": "Ordinary",
                    "evaluation_split": "ID",
                    "scenario_seed": scenario,
                    "canonical_objective": base + 2.0,
                },
                {
                    "method": "Planner",
                    "evaluation_split": "ID",
                    "scenario_seed": scenario,
                    "canonical_objective": base + 4.0,
                },
            ]
        )
    summary, scenarios = scenario_paired_policy_bootstrap(
        rows,
        comparator_method="Planner",
        reference_method="Ordinary",
        evaluation_splits=("ID",),
        resamples=500,
        seed=3,
    )
    assert len(summary) == 1
    assert summary[0]["mean_paired_difference"] == pytest.approx(3.0)
    assert summary[0]["reference_runs_per_scenario_min"] == 2
    assert summary[0]["comparator_runs_per_scenario_min"] == 1
    assert summary[0]["positive_scenario_count"] == 2
    assert len(scenarios) == 2
