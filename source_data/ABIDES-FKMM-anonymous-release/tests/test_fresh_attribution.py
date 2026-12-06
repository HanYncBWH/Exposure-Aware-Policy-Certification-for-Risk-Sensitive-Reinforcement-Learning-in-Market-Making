from __future__ import annotations

import pytest

from ai_rl_continuation.fresh_attribution import (
    canonical_closure_epsilon,
    reconstructed_canonical_objective,
    scenario_paired_component_bootstrap,
)


def _episode(method: str, model_seed: int, scenario: int, offset: float) -> dict:
    row = {
        "method": method,
        "training_seed": model_seed,
        "evaluation_split": "ID",
        "scenario_seed": scenario,
        "decision_start_spread_capture_pnl": 10.0 + offset,
        "post_fill_price_move_pnl": 2.0,
        "existing_inventory_mtm_pnl": -1.0,
        "maker_rebate": 0.5,
        "transaction_fee": 0.25,
        "terminal_liquidation_cost": 1.0,
        "inventory_penalty": 0.75,
    }
    row["canonical_objective"] = reconstructed_canonical_objective(row)
    return row


def test_signed_component_identity_closes() -> None:
    row = _episode("Ordinary-DDQN", 0, 1, 0.0)
    assert row["canonical_objective"] == pytest.approx(9.5)
    assert canonical_closure_epsilon(row) == pytest.approx(0.0)


def test_scenario_bootstrap_averages_reference_models_before_resampling() -> None:
    rows = [
        _episode("Ordinary-DDQN", 0, 1, 0.0),
        _episode("Ordinary-DDQN", 1, 1, 2.0),
        _episode("Planner", -1, 1, 3.0),
        _episode("Ordinary-DDQN", 0, 2, 1.0),
        _episode("Ordinary-DDQN", 1, 2, 3.0),
        _episode("Planner", -1, 2, 4.0),
    ]
    summaries, scenarios, closure = scenario_paired_component_bootstrap(
        rows,
        comparator_method="Planner",
        evaluation_splits=("ID",),
        resamples=500,
        seed=7,
    )
    objective = next(row for row in summaries if row["component"] == "canonical_objective")
    spread = next(row for row in summaries if row["component"] == "spread_capture")
    assert objective["scenario_cluster_count"] == 2
    assert objective["reference_models_per_scenario"] == 2
    assert objective["mean_paired_difference"] == pytest.approx(2.0)
    assert spread["mean_paired_difference"] == pytest.approx(2.0)
    assert objective["positive_scenario_count"] == 2
    assert len(scenarios) == 2 * 8
    assert closure["maximum_scenario_component_closure_epsilon"] < 1.0e-12
    assert closure["maximum_bootstrap_draw_component_closure_epsilon"] < 1.0e-12
